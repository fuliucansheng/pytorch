# Owner(s): ["module: inductor"]

import ast
import pathlib
import tempfile
import types
from unittest import mock

import sympy

import torch
from torch._inductor import codecache, config
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.utils._sympy.printers import CppPrinter


if __package__:
    from . import test_aot_inductor as aoti_tests
else:
    import test_aot_inductor as aoti_tests


class AOTIWrapperSourceTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_windows_embedding_actual_caller_isolates_interleaved_outputs(self):
        produced_objects = []
        linked_outputs = {}

        def build_options(**options):
            return types.SimpleNamespace(
                compile_only=options.get("compile_only", False)
            )

        def builder(name, sources, BuildOption, output_dir="."):
            extension = ".obj" if BuildOption.compile_only else ".pyd"
            target = pathlib.Path(output_dir) / (name + extension)
            source_paths = [sources] if isinstance(sources, str) else sources

            def build():
                content = b"\n".join(
                    pathlib.Path(source).read_bytes() for source in source_paths
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

            return types.SimpleNamespace(
                build=build,
                get_command_line=lambda: "mock-native-compiler",
                get_target_file_path=lambda: str(target),
            )

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)

            def compile_model(name):
                kernel_name = "kernel_" + name
                cubin = root / (name + ".cubin")
                cubin.write_bytes(("image_" + name).encode())
                graph = types.SimpleNamespace(
                    aot_mode=True,
                    constants={},
                    folded_constants=set(),
                    mutated_buffers=set(),
                    torchbind_constants={},
                    device_type="cuda",
                    wrapper_code=types.SimpleNamespace(
                        _kernel_name_to_body={kernel_name: "kernel"}
                    ),
                )
                with (
                    config.patch(
                        {
                            "aot_inductor.output_path": str(root / (name + ".pyd")),
                            "aot_inductor.package": False,
                            "aot_inductor.package_cpp_only": False,
                            "aot_inductor.dynamic_linkage": True,
                            "aot_inductor.precompile_headers": False,
                            "aot_inductor.embed_kernel_binary": True,
                            "aot_inductor.emit_multi_arch_kernel": False,
                            "aot_inductor.metadata": {},
                            "trace.provenance_tracking_level": 0,
                            "trace.provenance_tracking_to_timeline": False,
                        }
                    ),
                    V.set_graph_handler(graph),
                    V.set_debug_handler(types.SimpleNamespace(output_code=mock.Mock())),
                    mock.patch.object(
                        codecache.CudaKernelParamCache,
                        "cache",
                        {kernel_name: {"cubin": str(cubin)}},
                    ),
                ):
                    output = codecache.AotCodeCompiler.compile(
                        graph,
                        "wrapper_" + name,
                        "kernel_" + name,
                        None,
                        device_type="cuda",
                        additional_files=[],
                    )
                linked_outputs[name] = pathlib.Path(output)

            def embed(cubins, output_dir, cpp_compiler="gcc"):
                target = pathlib.Path(output_dir) / "cubins_combined.obj"
                target.write_bytes(pathlib.Path(cubins[0][0]).read_bytes())
                produced_objects.append(target)
                if cubins[0][1] == "kernel_a":
                    compile_model("b")
                return str(target)

            with (
                mock.patch.multiple(
                    codecache,
                    _IS_WINDOWS=True,
                    _set_gpu_runtime_env=mock.Mock(),
                    pick_vec_isa=mock.Mock(return_value=None),
                    CppTorchDeviceOptions=build_options,
                    CppBuilder=builder,
                    CUDACodeCache=mock.Mock(
                        return_value=types.SimpleNamespace(aot_kernels_o=[])
                    ),
                    get_device_information=mock.Mock(return_value={}),
                    determine_aoti_mmap_flags=mock.Mock(return_value=(False, False)),
                    get_cpp_compiler=mock.Mock(return_value="mock-native-compiler"),
                    get_cpp_wrapper_cubin_path_name=mock.Mock(return_value="cubin"),
                    run_asm_build_object=mock.Mock(
                        side_effect=lambda source, target, cwd: pathlib.Path(
                            target
                        ).write_bytes(b"constants")
                    ),
                    batch_convert_cubins_to_obj=embed,
                    sys=types.SimpleNamespace(platform="win32", byteorder="little"),
                ),
                mock.patch.object(torch.version, "hip", None),
            ):
                compile_model("a")

            self.assertEqual(len(produced_objects), 2)
            self.assertNotEqual(produced_objects[0], produced_objects[1])
            self.assertEqual(linked_outputs["a"].parent, root)
            self.assertEqual(linked_outputs["b"].parent, root)
            self.assertIn(b"image_a", linked_outputs["a"].read_bytes())
            self.assertNotIn(b"image_b", linked_outputs["a"].read_bytes())
            self.assertIn(b"image_b", linked_outputs["b"].read_bytes())
            for target in produced_objects:
                self.assertFalse(target.exists())

    def grid_info(self, source):
        kernel = types.SimpleNamespace(
            configs=[
                types.SimpleNamespace(kwargs={"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 4}),
                types.SimpleNamespace(kwargs={"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 4}),
            ]
        )
        triton = types.SimpleNamespace(
            cdiv=lambda numerator, denominator: (numerator + denominator - 1)
            // denominator
        )
        with mock.patch.object(aoti_tests, "triton", triton, create=True):
            return aoti_tests.get_triton_grid_info(kernel, 128, source)

    def test_grid_integer_suffixes(self):
        for suffix in ("L", "LL"):
            grid, expected = self.grid_info(f"uint32_t grid_0 = 2{suffix};")
            self.assertEqual(expected, [2, 1])
            self.assertEqual(grid, 2)
            self.assertIn(grid, expected)

    def test_grid_missing_and_invalid_values(self):
        for source in (
            "",
            "uint32_t grid_1 = 2LL;",
            "uint32_t grid_0 = -2LL;",
            "uint32_t grid_0 = 2LLL;",
            "uint32_t grid_0 = 2ULL;",
            "uint32_t grid_0 = 2;",
        ):
            grid, expected = self.grid_info(source)
            self.assertIsNone(grid)
            self.assertEqual(expected, [2, 1])

    def test_wrong_grid_still_fails_membership(self):
        grid, expected = self.grid_info("uint32_t grid_0 = 999LL;")
        self.assertEqual(grid, 999)
        with self.assertRaises(AssertionError):
            self.assertIn(grid, expected)

    def test_cpp_integer_suffix_platform_contract(self):
        expression = sympy.Max(512, sympy.Symbol("u0", integer=True))
        for platform_name, suffix in (
            ("linux", "L"),
            ("darwin", "LL"),
            ("win32", "LL"),
        ):
            with mock.patch("sys.platform", platform_name):
                printed = CppPrinter().doprint(expression)
            self.assertEqual(
                printed,
                f"std::max(static_cast<int64_t>(512{suffix}), static_cast<int64_t>(u0))",
            )

    def test_package_child_preserves_path_boundaries(self):
        paths = (
            r"C:\Users\example\folder with spaces\model.pt2",
            'C:\\Users\\example\\quoted "model"\\package.pt2',
            "/tmp/model's directory/package.pt2",
            pathlib.Path("model with spaces.pt2"),
        )
        for model_path in paths:
            source = aoti_tests._aoti_load_package_script(model_path)
            parsed = ast.parse(source, filename="generated_aoti_package_child.py")
            self.assertEqual(
                ast.literal_eval(parsed.body[-1].value.args[0]), str(model_path)
            )
        broken_source = (
            f'import torch\ntorch._inductor.aoti_load_package("{paths[0]}")\n'
        )
        with self.assertRaises(SyntaxError):
            ast.parse(
                broken_source, filename="original_unescaped_aoti_package_child.py"
            )


if __name__ == "__main__":
    run_tests()
