"""Choose one connected mixed-precision region and check its CPU execution graph."""
from collections import Counter
from math import isfinite
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

HEAVY_OPS = ("Conv", "MatMul", "Gemm")
# Follow activation input 0 for layout operations. A residual Add may continue
# one path; the other operand can enter the block at a separate boundary.
BRIDGES = ("Add", "Relu", "MaxPool", "Identity", "Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze")
POLICY = "connected_int8_block_v1"


def calibration_options(source):
    """Measure bridge activations too, without quantizing bridges in the INT8 baseline."""
    import onnx
    graph = onnx.load(str(source), load_external_data=False).graph
    names = [n.name for n in graph.node if n.domain in ("", "ai.onnx") and n.op_type in HEAVY_OPS]
    if not names or not all(names) or len(set(names)) != len(names):
        return {"op_types_to_quantize": list(HEAVY_OPS)}
    return {"op_types_to_quantize": [*HEAVY_OPS, *BRIDGES], "nodes_to_quantize": names}


def linear_chains(graph, allowed):
    """List (compute node, intervening bridge names) in activation-flow order."""
    # Store predecessors instead of assuming ONNX node order is a linear chain:
    # siblings in a residual network may be interleaved in the file.
    tails, parents, continued = {}, {}, set()
    for node in graph.node:
        if node.domain not in ("", "ai.onnx") or not node.input or not node.output:
            continue
        previous = tails.get(node.input[0])
        if node.op_type in HEAVY_OPS and node.name in allowed:
            parent, bridges, depth = previous or (None, (), 0)
            parents[node.name] = (parent, bridges)
            continued.add(parent)
            tails[node.output[0]] = (node.name, (), depth + 1)
        elif node.name and node.op_type in BRIDGES:
            if node.op_type == "Add":
                incoming = (tails[t] for t in node.input if t in tails)
                previous = max(incoming, key=lambda end: end[2], default=None)
            if previous:
                parent, bridges, depth = previous
                tails[node.output[0]] = (parent, (*bridges, node.name), depth)
    chains = []
    for end in parents.keys() - continued:
        chain = []
        while end is not None:
            parent, bridges = parents[end]
            chain.append((end, bridges))
            end = parent
        if len(chain) >= 2:
            chains.append(chain[::-1])
    return chains


def block_policies(chains, scores, eligible_count):
    """Rank contiguous windows by mean layer sensitivity, keeping two per length."""
    if any(not isfinite(value) or value < 0 for value in scores.values()):
        raise ValueError("Finite nonnegative layer sensitivities required")
    longest = min(max(map(len, chains), default=0), eligible_count - 1)
    if longest < 2:
        return
    lengths = {longest}
    length = 2
    while length < longest:
        lengths.add(length)
        length *= 2
    for length in sorted(lengths):
        windows = {}
        for chain in chains:
            for offset in range(len(chain) - length + 1):
                window = chain[offset:offset + length]
                names = [node for node, _ in window]
                bridges = [b for _, between in window[1:] for b in between]
                windows[tuple(names)] = (sum(scores[n] for n in names) / length, names, bridges)
        for rank, (_, names, bridges) in enumerate(sorted(windows.values())[:2], start=1):
            yield {"name": f"mixed_block_{length}_{rank}", "nodes": names, "bridges": bridges}


def integer_path_stats(graph, selected=()):
    """Track the actual requested kernel sequence, not a different equally long path."""
    depths, matched = {}, {}
    counts = Counter()
    longest = verified = 0
    names = set(selected)
    for node in graph.node:
        op = node.op_type
        counts[op] += 1
        if not node.input or not node.output:
            continue
        source = node.input[0]
        length, prefix = depths.get(source, 0), matched.get(source, 0)
        if op in ("QLinearConv", "QLinearMatMul", "QGemm"):
            length += 1
            longest = max(longest, length)
            # ORT preserves the source name or appends quantization/layout suffixes.
            # Unknown kernels can carry integers, but cannot verify a requested layer.
            name = node.name
            while name not in names:
                base = re.sub(r"(?:_token_\d+|_quant)$", "", name)
                if base == name:
                    break
                name = base
            if name in names:
                if prefix < len(selected) and name == selected[prefix]:
                    prefix += 1
                else:
                    prefix = int(name == selected[0])
            verified = max(verified, prefix)
        elif op == "QLinearAdd":
            other = node.input[3]
            length = max(length, depths.get(other, 0))
            prefix = max(prefix, matched.get(other, 0))
        elif op not in ("Identity", "Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "MaxPool"):
            # Includes Q and DQ: returning to float breaks the integer path.
            continue
        depths[node.output[0]], matched[node.output[0]] = length, prefix
    info = {"longest_int8_path": longest, "quantize_ops": counts["QuantizeLinear"],
            "dequantize_ops": counts["DequantizeLinear"]}
    if selected:
        info["verified_layers"] = verified
    return info


def inspect_cpu_block(path, settings, sample=None, *, selected=()):
    """Use the target ORT optimizer for inspection; publish only the portable graph."""
    import onnx
    import onnxruntime as ort
    from runtime.onnx_session import cpu_session_options

    with TemporaryDirectory(dir=Path(path).parent) as scratch:
        optimized = Path(scratch) / "cpu.onnx"
        options = cpu_session_options(**settings)
        options.log_severity_level = 3
        options.optimized_model_filepath = str(optimized)
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        info = integer_path_stats(onnx.load(str(optimized), load_external_data=False).graph, selected)
        if sample is not None:
            feed = {session.get_inputs()[0].name: sample}
            session.run(None, feed)
            times = []
            for _ in range(5):
                start = perf_counter()
                session.run(None, feed)
                times.append((perf_counter() - start) * 1000)
            info["probe_median_ms"] = median(times)
        del session
        return info
