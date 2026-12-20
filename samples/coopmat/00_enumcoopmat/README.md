# enumcoopmat

## Sample Purpose

This is a simple sample that queries and prints the cooperative matrix variants that are supported by all OpenCL devices that support the cooperative matrix extension.

Cooperative matrices are described in the OpenCL extension [cl_khr_cooperative_matrix](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html#cl_khr_cooperative_matrix).
This is an optional extension and some devices may not support cooperative matrices.

For each supported cooperative matrix variant, the sample prints:

* The matrix M, N, and K sizes.
* The matrix types for the A, B, C, and result matrices.
* Whether the matrix variant saturates the accumulation result.

## Key APIs and Concepts

```c
clGetDeviceCooperativeMatrixInfoKHR
```
