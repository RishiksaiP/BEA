"""Static analysis of a benign, operator-selected binary with installed PyGhidra."""

import hashlib
from collections.abc import Callable, Iterator
from importlib import import_module
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict

MAX_BINARY_BYTES = 4 * 1024 * 1024


def inspect_ghidra(
    source: Path,
    installation: Path,
    limit: int,
    *,
    query: tuple[str, ...] = (),
    summary: bool = False,
    payload: bytes | None = None,
    java_home: Path | None = None,
    semantic_sites: tuple[str, ...] = (),
) -> dict[str, object]:
    installation = installation.resolve(strict=True)
    if not (installation / "Ghidra" / "application.properties").is_file():
        raise ValueError("Select an installed Ghidra distribution directory.")
    try:
        api = import_module("pyghidra")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the PyGhidra package from the selected Ghidra distribution."
        ) from error
    if payload is None:
        from bea.evaluation.source_candidate import _read_artifact

        payload = _read_artifact(source, MAX_BINARY_BYTES)
    if not payload.startswith((b"MZ", b"\x7fELF")):
        raise ValueError("Select a benign native PE or ELF binary.")
    if java_home is None:
        api.start(install_dir=installation)
    else:
        launcher = api.HeadlessPyGhidraLauncher(install_dir=installation)
        launcher.java_home = java_home
        launcher.add_vmargs("-Xms64m", "-Xmx384m", "-XX:ActiveProcessorCount=2")
        launcher.start()
    decompiler_type = import_module("ghidra.app.decompiler").DecompInterface
    block_type = import_module("ghidra.program.model.block").BasicBlockModel
    with TemporaryDirectory(prefix="bea-ghidra-") as folder:
        root = Path(folder)
        snapshot = root / "sample.bin"
        snapshot.write_bytes(payload)
        with api.open_program(
            snapshot, project_location=root, project_name="inspection", analyze=False
        ) as flat:
            program = flat.getCurrentProgram()
            # PyGhidra 3.2 cancels the supplied monitor even after successful analysis.
            # The managed worker enforces the wall-clock limit on the entire process.
            api.analyze(program, api.task_monitor(45))
            decompiler = decompiler_type()
            blocks = block_type(program)
            try:
                if not decompiler.openProgram(program):
                    raise RuntimeError("Ghidra could not initialize the decompiler.")
                manager = program.getFunctionManager()
                semantics = []
                if semantic_sites:
                    address_space = program.getAddressFactory().getDefaultAddressSpace()
                    for site in semantic_sites:
                        caller = manager.getFunctionContaining(address_space.getAddress(site))
                        semantics.append(
                            _evaluate_call_site(manager, decompiler, api, caller, site)
                        )
                candidates = manager.getFunctions(True)
                functions: list[dict[str, object]]
                if not query:
                    functions = [
                        {"name": str(item.getName()), "entry": str(item.getEntryPoint())}
                        for item in islice(candidates, limit)
                    ]
                    if not summary:
                        candidates = manager.getFunctions(True)
                        functions = [
                            _function_report(program, item, decompiler, blocks, api.task_monitor(5))
                            for item in islice(candidates, limit)
                        ]
                else:
                    functions = [
                        _function_report(program, item, decompiler, blocks, api.task_monitor(5))
                        for item in islice(
                            (
                                item
                                for item in islice(candidates, 8192)
                                if any(
                                    name.casefold()
                                    in (str(item.getName()).casefold(), str(item.getEntryPoint()))
                                    for name in query
                                )
                            ),
                            limit,
                        )
                    ]
            finally:
                decompiler.dispose()
            return {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "format": str(program.getExecutableFormat()),
                "language": str(program.getLanguageID()),
                "image_base": str(program.getImageBase()),
                "function_count": int(manager.getFunctionCount()),
                "function_limit": limit,
                "functions": functions,
                **({"derived_call_results": semantics} if semantic_sites else {}),
                "strings": [
                    {
                        "address": str(data.getAddress()),
                        "value": str(data.getValue())[:160],
                        "references": [
                            str(ref.getFromAddress())
                            for ref in islice(
                                program.getReferenceManager().getReferencesTo(data.getAddress()), 8
                            )
                        ],
                    }
                    for data in islice(
                        (
                            item
                            for item in islice(program.getListing().getDefinedData(True), 2048)
                            if item.hasStringValue()
                        ),
                        16,
                    )
                ],
                "symbols": [
                    {"name": str(symbol.getName())[:100], "address": str(symbol.getAddress())}
                    for symbol in islice(
                        (
                            item
                            for item in islice(program.getSymbolTable().getDefinedSymbols(), 1024)
                            if program.getMemory().contains(item.getAddress())
                        ),
                        16,
                    )
                ],
            }


def _java_iterator(items: Any) -> Iterator[Any]:
    while items.hasNext():
        yield items.next()


def _signed(bits: int, width: int) -> int:
    return bits - (1 << width) if bits & (1 << (width - 1)) else bits


def _integer_op(op: str, args: list[int], widths: list[int], width: int) -> int:
    if op in {"COPY", "CAST", "INT_ZEXT", "INT_SEXT"} and len(args) == 1:
        same_width = widths[0] == width
        if (op in {"COPY", "CAST"} and same_width) or (
            op in {"INT_ZEXT", "INT_SEXT"} and widths[0] < width
        ):
            return _signed(args[0], widths[0]) if op == "INT_SEXT" else args[0]
    if op == "SUBPIECE" and len(args) == 2 and (args[1] * 8 + width) <= widths[0]:
        return args[0] >> (args[1] * 8)
    if op == "BOOL_NEGATE" and widths == [8] and width == 8 and args[0] in (0, 1):
        return 1 - args[0]
    if len(args) == 2 and widths[0] == widths[1]:
        a, b = args
        if width == widths[0]:
            match op:
                case "INT_ADD":
                    return a + b
                case "INT_SUB":
                    return a - b
                case "INT_MULT":
                    return a * b
                case "INT_AND":
                    return a & b
                case "INT_OR":
                    return a | b
                case "INT_XOR":
                    return a ^ b
        if width == 8:
            if op in {"INT_SLESS", "INT_SLESSEQUAL"}:
                a, b = (_signed(value, widths[0]) for value in args)
            match op:
                case "INT_EQUAL":
                    return int(a == b)
                case "INT_NOTEQUAL":
                    return int(a != b)
                case "INT_LESS" | "INT_SLESS":
                    return int(a < b)
                case "INT_LESSEQUAL" | "INT_SLESSEQUAL":
                    return int(a <= b)
    raise ValueError(f"Unsupported P-code operation or widths: {op}.")


class IntegerPath(TypedDict):
    width: int
    bits: int
    signed: int
    dependencies: list[dict[str, object]]


def _evaluate_integer_path(
    function: Any,
    arguments: list[tuple[int, int]],
    direct_callee: Callable[[Any, list[tuple[int, int]]], IntegerPath] | None = None,
) -> IntegerPath:
    blocks = function.getBasicBlocks()
    if not 1 <= len(blocks) <= 32:
        raise ValueError("Function exceeds the basic block budget.")
    entry = function.getFunction().getEntryPoint()
    block = blocks[0]
    if block.getStart() != entry:
        raise ValueError("Cannot establish the entry block.")
    previous = None
    visited: set[int] = set()
    values: dict[Any, int] = {}
    dependencies: list[dict[str, object]] = []

    def read(node: Any) -> int:
        width = int(node.getSize()) * 8
        if not 8 <= width <= 64:
            raise ValueError("Unsupported varnode width.")
        if node.isConstant():
            return int(node.getOffset()) & ((1 << width) - 1)
        if node in values:
            return values[node]
        high = node.getHigh()
        if (
            node.isInput()
            and high is not None
            and str(high.getClass().getSimpleName()) == "HighParam"
        ):
            index = int(high.getSlot())
            if 0 <= index < len(arguments) and arguments[index][0] == width:
                return arguments[index][1]
        raise ValueError("Varnode requires an unresolved input or memory value.")

    while block.getIndex() not in visited:
        visited.add(block.getIndex())
        next_block = None
        phi_values: dict[Any, int] = {}
        for operation in _java_iterator(block.getIterator()):
            if len(dependencies) >= 96:
                raise ValueError("Path exceeds the P-code operation budget.")
            op = str(operation.getMnemonic())
            site = str(operation.getSeqnum().getTarget())
            output = operation.getOutput()
            args = list(operation.getInputs())
            trace: dict[str, object] = {"site": site, "operation": op}
            dependencies.append(trace)
            if op == "MULTIEQUAL":
                incoming = [i for i in range(block.getInSize()) if block.getIn(i) == previous]
                if (
                    len(incoming) != 1
                    or len(args) != block.getInSize()
                    or output is None
                    or not (output.isUnique() or output.isRegister())
                    or output.getSize() != args[incoming[0]].getSize()
                ):
                    raise ValueError("Cannot resolve the incoming SSA value.")
                phi_values[output] = read(args[incoming[0]])
                continue
            values.update(phi_values)
            phi_values.clear()
            if op == "RETURN" and len(args) == 2:
                width = int(args[1].getSize()) * 8
                result = read(args[1])
                return {
                    "width": width,
                    "bits": result,
                    "signed": _signed(result, width),
                    "dependencies": dependencies,
                }
            if op == "CBRANCH" and len(args) == 2 and block.getOutSize() == 2:
                condition = read(args[1])
                if condition not in (0, 1):
                    raise ValueError("Conditional branch does not yield a Boolean.")
                next_block = block.getTrueOut() if condition else block.getFalseOut()
                trace["successor"] = str(next_block.getStart())
                break
            if op == "BRANCH" and block.getOutSize() == 1:
                next_block = block.getOut(0)
                break
            widths = [int(arg.getSize()) * 8 for arg in args]
            if op == "CALL" and direct_callee is not None and 1 <= len(args) <= 5:
                if output is None:
                    raise ValueError("Nested call has no recovered output.")
                width = int(output.getSize()) * 8
                if not (output.isUnique() or output.isRegister()) or not 8 <= width <= 64:
                    raise ValueError("Nested call output storage or width is unsupported.")
                nested = direct_callee(
                    args[0],
                    [(size, read(arg)) for size, arg in zip(widths[1:], args[1:], strict=True)],
                )
                if nested["width"] != width or len(dependencies) + len(nested["dependencies"]) > 96:
                    raise ValueError("Nested return width or combined path budget is unsupported.")
                trace["target"] = str(args[0].getAddress())
                dependencies.extend(nested["dependencies"])
                values[output] = nested["bits"]
                continue
            if output is None or not (output.isUnique() or output.isRegister()):
                raise ValueError(f"Unsupported side effect or control operation: {op}.")
            width = int(output.getSize()) * 8
            if not 8 <= width <= 64:
                raise ValueError("Unsupported result width.")
            operands = [read(arg) for arg in args]
            values[output] = _integer_op(op, operands, widths, width) & ((1 << width) - 1)
        if next_block is None:
            if block.getOutSize() != 1:
                raise ValueError("Cannot resolve a unique successor or return value.")
            next_block = block.getOut(0)
        previous, block = block, next_block
    raise ValueError("Loops are outside the supported path.")


def _evaluate_call_site(
    manager: Any, decompiler: Any, api: Any, caller: Any, site: str
) -> dict[str, object]:
    proof: dict[str, object] = {"status": "unsupported", "site": site}
    try:
        if caller is None:
            raise ValueError("No containing caller.")
        proof["caller"] = str(caller.getEntryPoint())
        origin = decompiler.decompileFunction(caller, 5, api.task_monitor(5)).getHighFunction()
        if origin is None:
            raise ValueError("Caller P-code unavailable.")
        calls = [
            op
            for op in islice(_java_iterator(origin.getPcodeOps()), 257)
            if str(op.getMnemonic()) == "CALL" and str(op.getSeqnum().getTarget()) == site
        ]
        if len(calls) != 1:
            raise ValueError("Select a uniquely resolved direct call instruction.")
        call = calls[0]
        callee = manager.getFunctionAt(call.getInput(0).getAddress())
        if callee is None or callee.isExternal() or callee.isThunk() or call.getOutput() is None:
            raise ValueError("Call lacks an internal callee with a recovered return value.")
        proof["callee"] = str(callee.getEntryPoint())
        args = list(call.getInputs())[1:]
        if len(args) > 4 or any(
            not arg.isConstant() or not 1 <= arg.getSize() <= 8 for arg in args
        ):
            raise ValueError("Call arguments must be recovered constants of at most 64 bits.")
        inputs = [(int(arg.getSize()) * 8, int(arg.getOffset())) for arg in args]
        inputs = [(width, bits & ((1 << width) - 1)) for width, bits in inputs]
        proof["arguments"] = [{"width": width, "bits": bits} for width, bits in inputs]
        body = decompiler.decompileFunction(callee, 5, api.task_monitor(5)).getHighFunction()
        if body is None or body.getLocalSymbolMap().getNumParams() != len(inputs):
            raise ValueError("Callee inputs cannot be matched to the recovered call arguments.")

        def direct_callee(target: Any, forwarded: list[tuple[int, int]]) -> IntegerPath:
            nested = manager.getFunctionAt(target.getAddress())
            if (
                nested is None
                or nested.isExternal()
                or nested.isThunk()
                or nested.getEntryPoint() == callee.getEntryPoint()
                or nested.getEntryPoint() == caller.getEntryPoint()
            ):
                raise ValueError("Nested call does not resolve to a distinct internal callee.")
            nested_body = decompiler.decompileFunction(
                nested, 5, api.task_monitor(5)
            ).getHighFunction()
            if nested_body is None or nested_body.getLocalSymbolMap().getNumParams() != len(
                forwarded
            ):
                raise ValueError("Nested callee inputs cannot be matched to the forwarded values.")
            return _evaluate_integer_path(nested_body, forwarded)

        result = _evaluate_integer_path(body, inputs, direct_callee)
        if result["width"] != int(call.getOutput().getSize()) * 8:
            raise ValueError("Caller and callee return widths differ.")
        return {**proof, **result, "status": "derived"}
    except ValueError as error:
        return {**proof, "reason": str(error)}


def _scalar_views(instructions: list[Any]) -> list[dict[str, object]]:
    scalar_type = import_module("ghidra.program.model.scalar").Scalar
    values: list[dict[str, object]] = []
    for instruction in instructions:
        for index in range(instruction.getNumOperands()):
            objects = instruction.getOpObjects(index)
            for operand in objects:
                if isinstance(operand, scalar_type) and (width := int(operand.bitLength())) > 0:
                    bits = int(operand.getUnsignedValue()) & ((1 << width) - 1)
                    values.append(
                        {
                            "site": str(instruction.getAddress()),
                            "mnemonic": str(instruction.getMnemonicString())[:32],
                            "immediate": len(objects) == 1
                            and instruction.getAddress(index) is None,
                            "operand": index,
                            "width": width,
                            "unsigned": bits,
                            "signed": bits - (1 << width) if bits >> (width - 1) else bits,
                        }
                    )
                    if len(values) == 16:
                        return values
    return values


def _call_paths(program: Any, root: Any, monitor: Any) -> list[list[dict[str, str]]]:
    """Follow known direct calls from one selected function, up to two hops."""
    manager = program.getFunctionManager()
    paths: list[list[dict[str, str]]] = []

    def edges(function: Any) -> Iterator[tuple[dict[str, str], Any]]:
        instructions = program.getListing().getInstructions(function.getBody(), True)
        for ins in islice(instructions, 64):
            if monitor.isCancelled():
                return
            for ref in ins.getReferencesFrom():
                if not ref.getReferenceType().isCall() or ref.getReferenceType().isComputed():
                    continue
                callee = manager.getFunctionAt(ref.getToAddress())
                if callee is not None:
                    yield (
                        {
                            "caller": str(function.getEntryPoint()),
                            "site": str(ref.getFromAddress()),
                            "target": str(callee.getEntryPoint()),
                            "caller_name": str(function.getName())[:100],
                            "target_name": str(callee.getName())[:100],
                        },
                        callee,
                    )

    for first, callee in islice(edges(root), 4):
        paths.append([first])
        if first["caller"] == first["target"]:
            continue
        for second, _ in islice(edges(callee), 3):
            paths.append([first, second])
    return paths


def _stack_frame(function: Any) -> dict[str, object]:
    frame = function.getStackFrame()
    return {
        "frame_size": int(frame.getFrameSize()),
        "local_size": int(frame.getLocalSize()),
        "parameter_size": int(frame.getParameterSize()),
        "return_address_offset": int(frame.getReturnAddressOffset()),
        "grows_negative": bool(frame.growsNegative()),
        "locals": [
            {
                "name": str(variable.getName())[:100],
                "offset": int(variable.getStackOffset()),
                "size": int(variable.getLength()),
                "type": str(variable.getDataType().getDisplayName())[:100],
            }
            for variable in islice(frame.getLocals(), 12)
        ],
    }


def _imported_calls(manager: Any, instructions: list[Any]) -> list[dict[str, str]]:
    imports = []
    for instruction in instructions:
        for ref in instruction.getReferencesFrom():
            if not ref.getReferenceType().isCall():
                continue
            target = manager.getFunctionAt(ref.getToAddress())
            if target is None:
                continue
            resolved = target.getThunkedFunction(True) if target.isThunk() else target
            if resolved is None or not resolved.isExternal():
                continue
            location = resolved.getExternalLocation()
            if location is not None:
                imports.append(
                    {
                        "site": str(ref.getFromAddress()),
                        "target": str(ref.getToAddress()),
                        "library": str(location.getLibraryName())[:100],
                        "symbol": str(location.getLabel())[:100],
                    }
                )
            if len(imports) == 8:
                return imports
    return imports


def _direct_call_values(high_function: Any) -> list[dict[str, object]]:
    """Read immediate arguments and direct SSA uses of recovered call returns."""
    if high_function is None:
        return []
    calls: list[dict[str, object]] = []
    for operation in islice(_java_iterator(high_function.getPcodeOps()), 256):
        if str(operation.getMnemonic()) != "CALL":
            continue
        values = [
            {
                "argument": index,
                "width": int(value.getSize()) * 8,
                "bits": int(value.getOffset()) & ((1 << (int(value.getSize()) * 8)) - 1),
            }
            for index, value in enumerate(islice(operation.getInputs(), 1, 9))
            if value.isConstant() and 0 < value.getSize() <= 8
        ]
        forwarded = [
            {"argument": index, "parameter": int(high.getSlot()), "width": int(value.getSize()) * 8}
            for index, value in enumerate(islice(operation.getInputs(), 1, 9))
            if (high := value.getHigh()) is not None
            and str(high.getClass().getSimpleName()) == "HighParam"
        ]
        output = operation.getOutput()
        uses = (
            [
                {
                    "site": str(use.getSeqnum().getTarget()),
                    "operation": str(use.getMnemonic()),
                    "inputs": [
                        index for index, operand in enumerate(use.getInputs()) if operand == output
                    ],
                }
                for use in islice(_java_iterator(output.getDescendants()), 8)
            ]
            if output is not None
            else []
        )
        if values or forwarded or uses:
            calls.append(
                {
                    "site": str(operation.getSeqnum().getTarget()),
                    "target": str(operation.getInput(0).getAddress()),
                    "constants": values,
                    **({"forwarded_parameters": forwarded} if forwarded else {}),
                    **({"return_uses": uses} if uses else {}),
                }
            )
        if len(calls) == 8:
            break
    return calls


def _global_accesses(program: Any, instructions: list[Any]) -> list[dict[str, object]]:
    references = program.getReferenceManager()
    manager = program.getFunctionManager()
    targets = list(
        dict.fromkeys(
            ref.getToAddress()
            for instruction in instructions
            for ref in instruction.getReferencesFrom()
            if ref.getToAddress().isMemoryAddress()
            and (ref.getReferenceType().isRead() or ref.getReferenceType().isWrite())
        )
    )
    graph = []
    for target in targets[:4]:
        block = program.getMemory().getBlock(target)
        if block is None or not block.isWrite():
            continue
        access = []
        for ref in islice(_java_iterator(references.getReferencesTo(target)), 24):
            kind = ref.getReferenceType()
            function = manager.getFunctionContaining(ref.getFromAddress())
            if function is not None and (kind.isRead() or kind.isWrite()):
                access.append(
                    {
                        "function": str(function.getEntryPoint()),
                        "site": str(ref.getFromAddress()),
                        "type": "READ_WRITE"
                        if kind.isRead() and kind.isWrite()
                        else "READ"
                        if kind.isRead()
                        else "WRITE",
                    }
                )
        graph.append(
            {
                "target": str(target),
                "accesses": access,
                "reference_count": int(references.getReferenceCountTo(target)),
            }
        )
    return graph


def _conditional_edges(instructions: list[Any]) -> list[dict[str, str]]:
    edges = []
    for instruction in instructions:
        flow = instruction.getFlowType()
        if not (flow.isJump() and flow.isConditional()) or flow.isComputed():
            continue
        targets = instruction.getFlows()
        fallthrough = instruction.getFallThrough()
        if targets is None or len(targets) != 1 or fallthrough is None:
            continue
        if not targets[0].isMemoryAddress() or not fallthrough.isMemoryAddress():
            continue
        edges.append(
            {
                "site": str(instruction.getAddress()),
                "mnemonic": str(instruction.getMnemonicString())[:32],
                "taken": str(targets[0]),
                "fallthrough": str(fallthrough),
            }
        )
        if len(edges) == 12:
            break
    return edges


def _function_report(
    program: Any, function: Any, decompiler: Any, blocks: Any, monitor: Any
) -> dict[str, object]:
    entry = function.getEntryPoint()
    instructions = list(islice(program.getListing().getInstructions(function.getBody(), True), 64))
    references = program.getReferenceManager().getReferencesTo(entry)
    manager = program.getFunctionManager()
    result = decompiler.decompileFunction(function, 5, monitor)
    complete = bool(result.decompileCompleted() and result.getDecompiledFunction() is not None)
    return {
        "name": str(function.getName()),
        "entry": str(entry),
        "stack_frame": _stack_frame(function),
        "global_accesses": _global_accesses(program, instructions),
        "conditional_edges": _conditional_edges(instructions),
        "imported_calls": _imported_calls(manager, instructions),
        "recovered_call_arguments": _direct_call_values(result.getHighFunction())
        if complete
        else [],
        "recovered_interface": {
            "signature": (
                str(result.getDecompiledFunction().getSignature())[:320] if complete else None
            ),
            "calling_convention": str(function.getCallingConventionName())[:80],
        },
        "instructions": [
            {"address": str(ins.getAddress()), "assembly": str(ins)[:256]}
            for ins in islice(instructions, 64)
        ],
        "scalar_operand_views": _scalar_views(instructions),
        "incoming_references": [
            {"from": str(ref.getFromAddress()), "type": str(ref.getReferenceType())}
            for ref in islice(references, 32)
        ],
        "caller_sites": [
            {"site": str(ref.getFromAddress()), "caller": str(caller.getEntryPoint())}
            for ref in islice(program.getReferenceManager().getReferencesTo(entry), 32)
            if ref.getReferenceType().isCall()
            and (caller := manager.getFunctionContaining(ref.getFromAddress())) is not None
        ],
        "outgoing_calls": sorted(
            (
                {"name": str(callee.getName()), "entry": str(callee.getEntryPoint())}
                for callee in islice(function.getCalledFunctions(monitor), 16)
            ),
            key=lambda item: item["entry"],
        ),
        "direct_call_paths": _call_paths(program, function, monitor),
        "call_sites": [
            {
                "site": str(ref.getFromAddress()),
                "target": str(ref.getToAddress()),
            }
            for ref in islice(
                (
                    ref
                    for instruction in instructions
                    for ref in instruction.getReferencesFrom()
                    if ref.getReferenceType().isCall()
                ),
                16,
            )
        ],
        "decompiled_c": str(result.getDecompiledFunction().getC())[:8192] if complete else None,
        "decompile_error": None if complete else str(result.getErrorMessage())[:512],
        "data_references": [
            {
                "site": str(reference.getFromAddress()),
                "target": str(reference.getToAddress()),
                "type": str(reference.getReferenceType()),
            }
            for reference in islice(
                (
                    reference
                    for instruction in instructions
                    for reference in instruction.getReferencesFrom()
                    if reference.getReferenceType().isData()
                ),
                12,
            )
        ],
        "control_flow": [
            {
                "start": str(block.getFirstStartAddress()),
                "end": str(block.getMaxAddress()),
                "edges": [
                    {
                        "site": str(edge.getReferent()),
                        "target": str(edge.getReference()),
                        "type": str(edge.getFlowType()),
                    }
                    for edge in islice(_java_iterator(block.getDestinations(monitor)), 6)
                ],
            }
            for block in islice(
                _java_iterator(blocks.getCodeBlocksContaining(function.getBody(), monitor)), 12
            )
        ],
    }


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("installation", type=Path)
    parser.add_argument("--query", action="append", default=[])
    parser.add_argument("--semantic-site", action="append", default=[])
    parser.add_argument("--java-home", type=Path)
    parser.add_argument("--wait-for-job", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 25), default=12)
    request = parser.parse_args()
    if request.wait_for_job and sys.stdin.buffer.readline(16) != b"analyze\n":
        parser.error("Native analysis worker did not receive its start signal.")
    with request.source.open("rb") as stream:
        data = stream.read(MAX_BINARY_BYTES + 1)
    if len(data) > MAX_BINARY_BYTES:
        parser.error("Native binary exceeds the 4 MiB input limit.")
    print(
        "BEA_GHIDRA_RESULT="
        + json.dumps(
            inspect_ghidra(
                request.source,
                request.installation,
                request.limit,
                query=tuple(request.query),
                summary=not request.query,
                payload=data,
                java_home=request.java_home,
                semantic_sites=tuple(request.semantic_site),
            ),
            ensure_ascii=True,
        )
    )
