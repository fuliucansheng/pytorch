# Owner(s): ["module: inductor"]

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.graph_utils import graph_code_equivalent


class TestGraphCode(TestCase):
    hw_classification = HardwareClassification.GENERIC

    original = """
def forward(self, size: "Sym(s11)", tensor: "f32[s11][1]cuda:0"):
    unused: "f32[s11][1]cuda:0" = torch.ops.aten.empty.memory_format([size])
    add: "f32[s11][1]cuda:0" = torch.ops.aten.add.Tensor(tensor, 1)
    return (add,)
"""

    @parametrize(
        "mutation",
        [
            "dataflow",
            "dtype",
            "stride",
            "missing_output",
        ],
    )
    def test_corrupt_graph_rejected(self, mutation):
        replacements = {
            "dataflow": ("add.Tensor(tensor, 1)", "add.Tensor(unused, 1)"),
            "dtype": ("f32[", "u8["),
            "stride": ("[1]cuda:0", "[2]cuda:0"),
            "missing_output": ("return (add,)", "return ()"),
        }
        before, after = replacements[mutation]
        self.assertFalse(
            graph_code_equivalent(self.original.replace(before, after), self.original)
        )

    def test_read_cannot_cross_kernel(self):
        original = """
def forward(self, value):
    read = torch.ops.aten.add.Tensor(value, 1)
    wrapped = torch.ops.higher_order.triton_kernel_wrapper_functional(kwargs={'value': value}, tensors_to_clone=['value'])
    return (read, wrapped)
"""
        reordered = """
def forward(self, value):
    wrapped = torch.ops.higher_order.triton_kernel_wrapper_functional(kwargs={'value': value}, tensors_to_clone=['value'])
    read = torch.ops.aten.add.Tensor(value, 1)
    return (read, wrapped)
"""
        self.assertFalse(
            graph_code_equivalent(
                reordered,
                original,
                actual_input_roles=("tensor",),
                expected_input_roles=("tensor",),
            )
        )

    def test_tma_input_roles_rejected(self):
        original = """
def forward(self, extent, left, right):
    zeros = torch.ops.aten.zeros_like.default(left, pin_memory=False)
    grid = (extent + 256 - 1) // 256
    wrapped = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx=0, constant_args_idx=0, grid=[(grid, 1, 1)], tma_descriptor_metadata={'in_desc_ptr0': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'in_desc_ptr1': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'out_desc_ptr': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor'))}, kwargs={'in_desc_ptr0': left, 'in_desc_ptr1': right, 'out_desc_ptr': zeros}, tensors_to_clone=['out_desc_ptr'], launch_kwargs=('BLOCK_SIZE',))
    result = wrapped['out_desc_ptr']
    return (result,)
"""
        self.assertFalse(
            graph_code_equivalent(
                original.replace("'in_desc_ptr0': left", "'in_desc_ptr0': right"),
                original,
                actual_input_roles=("n", "a", "b"),
                expected_input_roles=("n", "a", "b"),
            )
        )


instantiate_parametrized_tests(TestGraphCode)

if __name__ == "__main__":
    run_tests()
