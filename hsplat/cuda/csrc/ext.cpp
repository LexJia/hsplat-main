#include "bindings.h"
// ext.cpp : 入口文件 。使用 PyBind11 定义了 Python 模块 _C ，并将 C++ 函数绑定到 Python 接口。
// 机制 : 当你在 Python 中调用 _C.cgh_gaussians_naive 时，程序流会跳转到 C++ 的 hsplat::cgh_gaussians_naive_tensor 函数
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &hsplat::add_tensor, "Add two tensors");
    m.def("cgh_gaussians_naive", &hsplat::cgh_gaussians_naive_tensor, "Naively compute CGH from Gaussians (summation model)");
    // m.def("rasterization_2dgs_wsr", &hsplat::rasterization_2dgs_wsr_tensor, "2DGS WSR Rasterization (CUDA)");
}
