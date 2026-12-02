import ast
import re
import textwrap

import networkx as nx


_PURE_GRAPH_CALLS = {
    "torch.ops.aten.add.Tensor",
    "torch.ops.aten.empty.memory_format",
    "torch.ops.aten.permute.default",
    "torch.ops.aten.slice.Tensor",
    "torch.ops.aten.zeros_like.default",
    "device",
}

_FUNCTIONAL_KERNEL = "torch.ops.higher_order.triton_kernel_wrapper_functional"


def _graph_code_dag(code, input_roles=None):
    module = ast.parse(textwrap.dedent(code).strip())
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        raise ValueError("Expected one FX forward function")
    function = module.body[0]
    if (
        function.name != "forward"
        or function.args.posonlyargs
        or function.args.vararg
        or function.args.kwarg
        or function.args.kwonlyargs
        or function.args.defaults
        or function.decorator_list
        or function.returns
    ):
        raise ValueError("Expected the positional FX forward ABI")
    if (
        not function.body
        or not isinstance(function.body[-1], ast.Return)
        or any(isinstance(statement, ast.Return) for statement in function.body[:-1])
    ):
        raise ValueError("Expected exactly one terminal graph return")
    parameters = function.args.args
    if not parameters or parameters[0].arg != "self":
        raise ValueError("Expected an FX self parameter")
    parameters = parameters[1:]
    if input_roles is not None and len(input_roles) != len(parameters):
        raise ValueError("Input role inventory does not match the graph ABI")
    if input_roles is not None and len(set(input_roles)) != len(input_roles):
        raise ValueError("Graph input roles must be unique")
    symbols = {}
    annotations = [parameter.annotation for parameter in parameters]
    annotations.sort(
        key=lambda annotation: isinstance(annotation, ast.Constant)
        and isinstance(annotation.value, str)
        and annotation.value.startswith("Sym(")
    )
    for annotation in annotations:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            for symbol in re.findall(r"\bs\d+\b", annotation.value):
                symbols.setdefault(symbol, f"s{len(symbols)}")

    def metadata(annotation):
        if annotation is None:
            return None
        if not isinstance(annotation, ast.Constant) or not isinstance(
            annotation.value, str
        ):
            raise ValueError("Expected an FX string annotation")
        return re.sub(r"\bs\d+\b", lambda match: symbols[match[0]], annotation.value)

    graph = nx.DiGraph()
    bindings = {}
    cleared = set()
    occurrences = {}

    def add_node(**attributes):
        identifier = len(graph)
        graph.add_node(identifier, **attributes)
        return identifier

    for index, parameter in enumerate(parameters):
        annotation = metadata(parameter.annotation)
        if input_roles is None:
            if annotation is None:
                raise ValueError(
                    "Unannotated graphs require independently observed input roles"
                )
            occurrence = occurrences.get(annotation, 0)
            occurrences[annotation] = occurrence + 1
            role = (annotation, occurrence)
        else:
            role = input_roles[index]
        bindings[parameter.arg] = add_node(
            kind="input", role=role, annotation=annotation
        )

    def expression(value):
        if isinstance(value, ast.Name):
            if value.id not in bindings:
                raise ValueError(f"Unbound graph value: {value.id}")
            if value.id in cleared:
                raise ValueError(f"Graph uses {value.id} after clearing it")
            return bindings[value.id]
        attributes = {"kind": type(value).__name__}
        children = []
        if isinstance(value, ast.Call):
            target = ast.unparse(value.func)
            if target not in _PURE_GRAPH_CALLS and target != _FUNCTIONAL_KERNEL:
                raise ValueError(f"Unsupported FX call: {target}")
            if any(keyword.arg is None for keyword in value.keywords):
                raise ValueError("Expanded FX keywords are unsupported")
            attributes["target"] = target
        elif isinstance(value, ast.Attribute):
            target = ast.unparse(value)
            if target not in {"torch.float32", "torch.uint8", "torch.strided"}:
                raise ValueError(f"Unsupported FX constant: {target}")
            return add_node(kind="constant_attribute", target=target)
        elif isinstance(value, ast.BinOp):
            if not isinstance(value.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
                raise ValueError("Unsupported FX arithmetic")
        elif isinstance(value, ast.UnaryOp):
            if not isinstance(value.op, ast.USub):
                raise ValueError("Unsupported FX unary arithmetic")
        elif isinstance(value, ast.Dict):
            if any(key is None for key in value.keys):
                raise ValueError("Expanded FX dictionaries are unsupported")
        elif not isinstance(
            value,
            (
                ast.Constant,
                ast.List,
                ast.Tuple,
                ast.Subscript,
                ast.keyword,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.FloorDiv,
                ast.USub,
            ),
        ):
            raise ValueError(f"Unsupported FX expression: {type(value).__name__}")
        for field, content in ast.iter_fields(value):
            if field == "ctx":
                continue
            if isinstance(value, ast.Call) and field == "func":
                continue
            if isinstance(content, ast.AST):
                children.append((field, expression(content)))
            elif isinstance(content, list):
                children.extend(
                    (f"{field}:{index}", expression(child))
                    for index, child in enumerate(content)
                )
            else:
                attributes[field] = repr(content)
        identifier = add_node(**attributes)
        for label, child in children:
            port = add_node(kind="port", label=label)
            graph.add_edge(identifier, port)
            graph.add_edge(port, child)
        return identifier

    previous_effect = None
    effect_epoch = 0
    output_count = 0
    for statement in function.body:
        if (
            isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Constant)
            and statement.value.value is None
        ):
            for target in statement.targets:
                if (
                    not isinstance(target, ast.Name)
                    or target.id not in bindings
                    or target.id in cleared
                ):
                    raise ValueError("Invalid graph lifetime cleanup")
                cleared.add(target.id)
            continue
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            if (
                len(targets) != 1
                or not isinstance(targets[0], ast.Name)
                or targets[0].id in bindings
            ):
                raise ValueError("Expected a single-assignment FX node")
            annotation = (
                metadata(statement.annotation)
                if isinstance(statement, ast.AnnAssign)
                else None
            )
            calls = [
                node for node in ast.walk(statement.value) if isinstance(node, ast.Call)
            ]
            operation_calls = [
                call for call in calls if ast.unparse(call.func) != "device"
            ]
            if operation_calls and (
                len(operation_calls) != 1 or operation_calls[0] is not statement.value
            ):
                raise ValueError("Expected one top-level FX operation per binding")
            identifier = add_node(
                kind="binding", annotation=annotation, effect_epoch=effect_epoch
            )
            graph.add_edge(identifier, expression(statement.value))
            bindings[targets[0].id] = identifier
            if any(ast.unparse(call.func) == _FUNCTIONAL_KERNEL for call in calls):
                if previous_effect is not None:
                    ordering = add_node(kind="effect_order")
                    graph.add_edge(identifier, ordering)
                    graph.add_edge(ordering, previous_effect)
                previous_effect = identifier
                effect_epoch += 1
        elif isinstance(statement, ast.Return) and statement.value is not None:
            if not isinstance(statement.value, ast.Tuple) or any(
                isinstance(node, ast.Call) for node in ast.walk(statement.value)
            ):
                raise ValueError("Expected an FX tuple of output values")
            identifier = add_node(kind="output")
            graph.add_edge(identifier, expression(statement.value))
            if previous_effect is not None:
                ordering = add_node(kind="effect_order")
                graph.add_edge(identifier, ordering)
                graph.add_edge(ordering, previous_effect)
            output_count += 1
        else:
            raise ValueError(f"Unsupported FX statement: {type(statement).__name__}")
    if output_count != 1:
        raise ValueError("Expected exactly one graph output")
    return graph


def graph_code_equivalent(
    actual, expected, *, actual_input_roles=None, expected_input_roles=None
):
    actual_graph = _graph_code_dag(actual, actual_input_roles)
    expected_graph = _graph_code_dag(expected, expected_input_roles)
    return nx.is_isomorphic(
        actual_graph,
        expected_graph,
        node_match=lambda actual_node, expected_node: actual_node == expected_node,
    )
