"""Runs a script from stdin that may only work inside the project folder: python -I python_guard.py ROOT TEMP CONTROL_FILES

An audit hook sees the file, process and network operations of the interpreter, however the script reaches them, and
cannot be removed. A violation ends the process, so a script cannot catch it and go on. The hook works from private
copies of everything it uses, because the script shares its process and may change any public name.

This stops scripts that stray and the known ways around the hook. It is not a sandbox: only the operating system can
hold code that is written to break out of its own process.
"""
import builtins
import importlib.util
import os
import re
import sys
import types

DENIED = (
    "socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.startfile", "os.symlink",
    "os.link", "os.kill", "pty.", "ctypes.", "winreg.", "_winapi.", "_wmi.", "webbrowser.", "urllib.", "http.client.",
    "ftplib.", "smtplib.", "imaplib.", "poplib.", "sqlite3.", "gc.get_", "cpython.PyInterpreterState_New",
    "sys.settrace", "sys.setprofile", "sys.monitoring", "sys.remote_exec",
)  # fmt: skip
NETWORK = ("socket.", "urllib.", "http.client.", "ftplib.", "smtplib.", "imaplib.", "poplib.")
ALLOWED = ("socket.gethostname",)
# These reach files or start code natively, where the hook sees nothing
MODULES_RE = re.compile(r"_?(?:tkinter|sqlite3|ctypes|interp\w+|xxsub\w+|xxinterp\w+|test\w*capi|testmulti\w+|remote_debugging|wmi)(?:\.|$)")
# Standard modules try to import these and manage without them
OPTIONAL = ("_interpreters", "_interpchannels", "_interpqueues", "_ctypes", "_remote_debugging", "_wmi", "_sqlite3", "_tkinter")
# Event name -> positions of its path arguments
CHANGES = {
    "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.rename": (0, 1), "os.truncate": (0,), "os.chmod": (0,),
    "os.utime": (0,), "_winapi.CopyFile2": (1,),
}  # fmt: skip
READS = {"os.listdir": (0,), "os.scandir": (0,), "os.chdir": (0,), "_winapi.CopyFile2": (0,)}


def private_paths() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_guard_paths", os.path.__file__)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = dict(vars(builtins))
    spec.loader.exec_module(module)
    module.os = types.SimpleNamespace(**vars(os))
    return module


def install(root: str, temp: str, control_files: str) -> None:
    paths = private_paths()
    realpath, normcase, sep, leave, write = paths.realpath, paths.normcase, os.sep, os._exit, os.write
    flush, encoding = sys.stdout.flush, sys.getfilesystemencoding()
    is_control = re.compile(control_files, re.IGNORECASE).search
    is_native, modules = MODULES_RE.match, sys.modules
    changing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    base = normcase(realpath(root))
    writable = (base, normcase(realpath(temp)))
    interpreter = tuple(normcase(realpath(p)) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix})

    def refuse(what: str) -> None:
        try:
            flush()
            write(2, f"Blocked: {what}. Scripts may only work with files inside the project folder.\n".encode("utf-8", "replace"))
        finally:
            leave(77)

    def inside(target: str, roots: tuple) -> bool:
        return any(target == r or target.startswith(r.rstrip(sep) + sep) for r in roots)

    def check(path: object, roots: tuple, what: str) -> None:
        kind = type(path)  # Never call into an object the script made
        if path is None or kind is int:
            return
        if kind is bytes:
            path = path.decode(encoding, "surrogateescape")
        elif kind is not str:
            refuse(f"{what} a path that is not plain text (use str(path))")
        if path.lower() in ("nul", "/dev/null"):
            return
        if path[:2].replace("\\", "/") == "//" and path[:4] != "\\\\?\\":
            refuse(f"{what} the network path {path}")
        target = normcase(realpath(path))
        if ":" in target[2:] or not inside(target, roots):
            refuse(f"{what} {path}")
        if what == "changing" and inside(target, (base,)) and is_control(target[len(base) :].replace(sep, "/")):
            refuse(f"changing {path}, a build or tool file (use write_file or edit_file for it)")

    def hook(event: str, args: tuple) -> None:
        try:
            if event == "open":
                path, mode, flags = args
                writes = any(c in mode for c in "wax+") if type(mode) is str else bool((flags or 0) & changing)
                check(path, writable if writes else writable + interpreter, "changing" if writes else "reading")
            elif event == "import":
                known = type(args[0]) is str
                if known and args[0] in modules and modules[args[0]] is None:
                    return  # Python itself refuses this one, and the importing module carries on
                if not known or is_native(args[0]):
                    refuse(f"the module {args[0]!s:.60}")
                if args[1] is not None:  # A native library
                    check(args[1], interpreter, "loading")
            elif event in CHANGES or event in READS:
                for i in CHANGES.get(event, ()):
                    check(args[i], writable, "changing")
                for i in READS.get(event, ()):
                    check(args[i], writable + interpreter, "reading")
            elif event.startswith(DENIED) and event not in ALLOWED:
                refuse("network access" if event.startswith(NETWORK) else event)
        except BaseException as exc:  # An error here would hand the script this frame
            refuse(f"{event} ({type(exc).__name__})")

    import _imp

    create_builtin = _imp.create_builtin

    def checked_builtin(spec: object) -> types.ModuleType:
        name = spec.name
        if type(name) is not str or is_native(name):
            refuse("that module")
        return create_builtin(types.SimpleNamespace(name=name))

    _imp.create_builtin = checked_builtin
    for name in OPTIONAL:
        sys.modules.setdefault(name, None)
    sys.addaudithook(hook)


def main() -> None:
    import linecache
    import traceback

    code = sys.stdin.buffer.read().decode("utf-8")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    root, temp, control_files = sys.argv[1:4]
    sys.argv = ["script"]
    sys.path[:0] = [root]
    sys.dont_write_bytecode = True
    linecache.cache["<script>"] = (len(code), None, code.splitlines(keepends=True), "")
    module = types.ModuleType("__main__")
    sys.modules["__main__"] = module
    install(root, temp, control_files)
    try:
        exec(compile(code, "<script>", "exec"), module.__dict__)
    except SystemExit:
        raise
    except BaseException as exc:
        traceback.print_exception(type(exc), exc, exc.__traceback__ and exc.__traceback__.tb_next)
        sys.exit(1)


if __name__ == "__main__":
    with open(__file__, encoding="utf-8") as source:
        private = {"__name__": "guard", "__builtins__": dict(vars(builtins))}
        exec(compile(source.read(), "guard", "exec"), private)
    private["main"]()
