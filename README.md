# 单机并行编程实验源码说明

作者：吴俐伽  
学号：1120250371

## 实验内容

本目录实现了一个面向大模型线性层核心计算的单精度矩阵乘法实验。程序包含四种实现：

- `serial`：串行基线；
- `openmp`：按输出矩阵行划分的 OpenMP 多线程版本；
- `simd_avx2`：使用 AVX2/FMA intrinsic 的 SIMD 版本；
- `openmp_avx2`：OpenMP 多线程与 AVX2 SIMD 结合版本。

## 编译

```powershell
g++ -O3 -march=native -mavx2 -mfma -fopenmp gemm_openmp_simd.cpp -o gemm_openmp_simd.exe
```

## 运行

运行一组完整实验并生成 `results.csv`：

```powershell
.\run_experiments.ps1
```

单独运行示例：

```powershell
.\gemm_openmp_simd.exe --n 768 --threads 8 --repeat 3 --mode omp_simd --schedule static --aligned 1
```

常用参数：

- `--n`：矩阵阶数；
- `--threads`：OpenMP 线程数；
- `--mode`：`all`、`serial`、`omp`、`simd`、`omp_simd`；
- `--schedule`：`static` 或 `dynamic`；
- `--aligned`：`1` 表示 32 字节对齐加载，`0` 表示故意构造非对齐地址并使用非对齐加载。

## 源码链接说明

当前提交材料中的源码位于 `并行计算/单机并行编程作业/code/`。如果课程平台要求填写线上 Git 链接，可将本目录直接上传到个人 Git 仓库后填写仓库地址。
