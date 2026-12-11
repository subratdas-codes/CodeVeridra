"""Private CPython AST transport. The worker entry point imports only stdlib."""

import _ast
import ast
import json
import os
import struct
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import cache
from pathlib import Path
from time import monotonic

_HEADER = struct.Struct("!4sI")
_VERSION = b"CVA1"
_REQUEST_LIMIT = 4 * 1024 * 1024
_RESPONSE_LIMIT = 32 * 1024 * 1024
_TIMEOUT = 15
_SCRIPT = Path(__file__).resolve()
_SYNTAX = {"SyntaxError", "IndentationError", "TabError"}


class ParserWorkerError(RuntimeError):
    """The isolated parser could not complete a validated exchange."""


def _read_frame(stream, limit):
    header = stream.read(_HEADER.size)
    if not header:
        raise EOFError
    version, size = _HEADER.unpack(header)
    if version != _VERSION or size > limit:
        raise ValueError("Invalid frame")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError
    return payload


def _write_frame(stream, payload, limit):
    if len(payload) > limit:
        raise ValueError("Frame exceeds limit")
    stream.write(_HEADER.pack(_VERSION, len(payload)))
    stream.write(payload)
    stream.flush()


def _json(value):
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def _encode_atom(value, nodes):
    if isinstance(value, ast.AST):
        index = len(nodes)
        nodes.append(value)
        return {"node": index}
    if value is Ellipsis:
        return {"ellipsis": None}
    if type(value) is bytes:
        return {"bytes": value.hex()}
    if type(value) is int:
        return {"int": hex(value)}
    if type(value) is float:
        return {"float": value.hex()}
    if type(value) is complex:
        return {"complex": [value.real.hex(), value.imag.hex()]}
    return value  # str, bool or None


def _encode_tree(root):
    # A flat breadth-first table keeps protocol nesting independent of AST depth.
    nodes = [root]
    payload = bytearray(b"A\n")
    for node in nodes:
        fields = []
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                fields.append([_encode_atom(item, nodes) for item in value])
            else:
                fields.append(_encode_atom(value, nodes))
        positions = [getattr(node, key, None) for key in node._attributes]
        row = _json([type(node).__name__, fields, positions])
        if len(payload) + len(row) + 1 > _RESPONSE_LIMIT:
            raise ValueError("AST exceeds transport limit")
        payload.extend(row)
        payload.append(10)
    return payload


# CPython 3.11 exposes the ASDL signatures on its builtin AST types. Later
# versions may add fields: use the same interpreter on both ends of the pipe.
_TYPES = {
    name: cls
    for name, cls in vars(_ast).items()
    if isinstance(cls, type)
    and issubclass(cls, ast.AST)
    and cls.__doc__
    and (cls.__doc__ == name or cls.__doc__.startswith(name + "("))
}


@cache
def _field_specs(cls):
    if not cls._fields:
        return ()
    signature = cls.__doc__.split("(", 1)[1].split(")", 1)[0]
    specs = [item.split() for item in signature.split(", ")]
    if tuple(name for _, name in specs) != cls._fields:
        raise ValueError("Unsupported AST field layout")
    return specs


def _decode_atom(value, spec, built):
    if value is None and spec.endswith("?"):
        return None
    spec = spec.rstrip("?")
    if type(value) is dict:
        if len(value) != 1:
            raise ValueError("Invalid AST tag")
        tag, data = next(iter(value.items()))
        if tag == "node" and type(data) is int:
            value = built.pop(data)  # Each child must exist and be used exactly once.
        elif tag == "int" and type(data) is str:
            value = int(data, 16)
        elif tag == "bytes" and type(data) is str:
            value = bytes.fromhex(data)
        elif tag == "float" and type(data) is str:
            value = float.fromhex(data)
        elif tag == "complex" and type(data) is list and len(data) == 2:
            value = complex(*(float.fromhex(part) for part in data))
        elif tag == "ellipsis" and data is None:
            value = Ellipsis
        else:
            raise ValueError("Invalid AST tag")
    if spec == "constant":
        valid = (
            value is None
            or value is Ellipsis
            or type(value) in (bool, int, float, complex, bytes, str)
        )
    elif spec in ("identifier", "string"):
        valid = type(value) is str
    elif spec == "int":
        valid = type(value) is int
    else:
        valid = isinstance(value, getattr(_ast, spec))
    if not valid:
        raise ValueError("Invalid AST field")
    return value


def _decode_reply(payload, deadline):
    kind, separator, body = payload.partition(b"\n")
    if not separator:
        raise ValueError("Missing response type")
    if kind == b"S":
        info = json.loads(body)
        if (
            type(info) is not list
            or len(info) != 5
            or info[0] not in _SYNTAX
            or any(p is not None and type(p) is not int for p in info[1:])
        ):
            raise ValueError("Invalid syntax diagnostic")
        return tuple(info)
    if kind != b"A":
        raise ValueError("Unknown response type")
    rows = body.splitlines()
    built = {}
    singletons = {}
    for index in reversed(range(len(rows))):
        if monotonic() >= deadline:
            raise TimeoutError
        row = json.loads(rows[index])
        if type(row) is not list or len(row) != 3:
            raise ValueError("Invalid AST record")
        name, fields, positions = row
        cls = _TYPES[name]
        if (
            type(fields) is not list
            or len(fields) != len(cls._fields)
            or type(positions) is not list
            or len(positions) != len(cls._attributes)
            or any(p is not None and type(p) is not int for p in positions)
        ):
            raise ValueError("Invalid AST record")
        values = {}
        for (spec, field), value in zip(_field_specs(cls), fields, strict=True):
            if spec.endswith("*"):
                if type(value) is not list:
                    raise ValueError("Expected AST field list")
                item_spec = spec[:-1]
                # CPython permits missing keys for **mapping and missing keyword defaults.
                if (name, field) in (("Dict", "keys"), ("arguments", "kw_defaults")):
                    item_spec += "?"
                value = [_decode_atom(item, item_spec, built) for item in value]
            else:
                value = _decode_atom(value, spec, built)
            values[field] = value
        if issubclass(
            cls, (ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)
        ):
            if cls not in singletons:
                singletons[cls] = cls()
            built[index] = singletons[cls]
        else:
            built[index] = cls(
                **values, **dict(zip(cls._attributes, positions, strict=True))
            )
    if len(built) != 1 or not isinstance(built.get(0), ast.Module):
        raise ValueError("Invalid AST root")
    return built[0]


def _serve():
    warnings.simplefilter("ignore")
    while True:
        try:
            text = _read_frame(sys.stdin.buffer, _REQUEST_LIMIT).decode("utf-8")
        except EOFError:
            return
        try:
            root = ast.parse(
                text, filename="<pinned-source>", mode="exec", feature_version=(3, 11)
            )
        except SyntaxError as error:
            reply = b"S\n" + _json(
                [
                    type(error).__name__,
                    error.lineno,
                    error.offset,
                    error.end_lineno,
                    error.end_offset,
                ]
            )
        else:
            reply = _encode_tree(root)
        _write_frame(sys.stdout.buffer, reply, _RESPONSE_LIMIT)


class ParserWorker:
    """One lazily launched sequential worker, owned by a single caller."""

    def __init__(self):
        self.process = None
        self.executor = None

    def __enter__(self):
        return self

    def _start(self):
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", str(_SCRIPT)],
            cwd=_SCRIPT.parent,
            env={k: os.environ[k] for k in ("SystemRoot",) if k in os.environ},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.executor = ThreadPoolExecutor(max_workers=1)

    def _exchange(self, payload):
        _write_frame(self.process.stdin, payload, _REQUEST_LIMIT)
        return _read_frame(self.process.stdout, _RESPONSE_LIMIT)

    def parse(self, text):
        if len(text) > _REQUEST_LIMIT:
            raise ParserWorkerError("Parser request exceeds transport limit")
        payload = text.encode("utf-8")
        if len(payload) > _REQUEST_LIMIT:
            raise ParserWorkerError("Parser request exceeds transport limit")
        try:
            deadline = monotonic() + _TIMEOUT
            if self.process is None:
                self._start()
            future = self.executor.submit(self._exchange, payload)
            response = future.result(timeout=max(0, deadline - monotonic()))
            result = _decode_reply(response, deadline)
            if monotonic() >= deadline:
                raise TimeoutError
            return result
        except TimeoutError:
            raise ParserWorkerError("Parser worker timed out") from None
        except (
            OSError,
            EOFError,
            ValueError,
            TypeError,
            LookupError,
            OverflowError,
            RuntimeError,
            MemoryError,
            struct.error,
        ):
            # Protocol, OS and codec errors can contain source-bearing values.
            raise ParserWorkerError("Parser worker failed") from None

    def __exit__(self, exc_type, exc, traceback):
        process = self.process
        if process is None:
            return
        try:
            if exc_type is None:
                process.stdin.close()  # EOF after a complete exchange.
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    raise ParserWorkerError("Parser worker did not exit") from None
                if process.returncode:
                    raise ParserWorkerError("Parser worker failed")
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if self.executor is not None:
                self.executor.shutdown(wait=True)
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.stdout.close()


if __name__ == "__main__":
    _serve()
