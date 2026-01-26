#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <functional>
#include <chrono>
#include <fstream>
#include <utility>
#include <tuple>


// For counting memory usage we need to override new and delete operators
size_t current_usage = 0;
size_t peak_usage = 0;

void* operator new(size_t size) {
    current_usage += size;
    if (current_usage > peak_usage) peak_usage = current_usage;
    return malloc(size);
}

void operator delete(void* ptr, size_t size) noexcept {
    current_usage -= size;
    free(ptr);
}

// one dimensional array will be faster than two dimensional, because processor will need to wait for responce
// from memory only once, while using a pointer (instead of going to the list of pointers, and only then to the element)
struct Matrix {
    int rows, cols;
    std::vector<double> data;

    Matrix(int r, int c) : rows(r), cols(c), data(r * c, 0.0) {}

    inline double& operator()(int r, int c) {
        return data[r * cols + c];
    }

    inline const double& operator()(int r, int c) const {
        return data[r * cols + c];
    }
};

Matrix add(const Matrix& A, const Matrix& B) {
    int n = A.rows;
    Matrix res(n, n);
    for (int i = 0; i < n * n; ++i) res.data[i] = A.data[i] + B.data[i];
    return res;
}

Matrix subtract(const Matrix& A, const Matrix& B) {
    int n = A.rows;
    Matrix res(n, n);
    for (int i = 0; i < n * n; ++i) res.data[i] = A.data[i] - B.data[i];
    return res;
}

Matrix multiply_naive(const Matrix& A, const Matrix& B) {
    if (A.cols != B.rows) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication");
    }

    Matrix C(A.rows, B.cols);

    for (int i = 0; i < A.rows; ++i) {
        for (int k = 0; k < A.cols; ++k) {
            // Cashing the value temp = A(i,k)
            double temp = A(i, k);

            for (int j = 0; j < B.cols; ++j) {
                C(i, j) += temp * B(k, j);
            }
        }
    }

    return C;
}

void print_matrix(const Matrix& M) {
    for (int i = 0; i < M.rows; ++i) {
        for (int j = 0; j < M.cols; ++j) {
            std::cout << M(i, j) << " ";
        }
        std::cout << "\n";
    }
}

void matrix_multiplication_test() {
    Matrix A(2, 3);
    A.data = {1, 2, 3, 4, 5, 6};

    Matrix B(3, 2);
    B.data = {7, 8, 9, 10, 11, 12};

    Matrix C = multiply_naive(A, B);
    print_matrix(C);
}

std::random_device rd;
std::mt19937 gen(rd());
Matrix random_matrix(int rows, int columns, int min_value=-1000000, int max_value=1000000) {
    std::uniform_int_distribution<> random_value(min_value, max_value);
    Matrix m(rows, columns);
    for(int i = 0;i < rows; i ++) {
        for(int j = 0;j < columns; j++) {
            m(i, j) = random_value(gen);
        }
    }
    return m;
}

// returns time of multiplication (in milliseconds) and used memory (in bytes)
std::pair<int, int> multiply_random_matrices(const std::function<Matrix(Matrix, Matrix)>& algorithm, int size) {
    int memory_usage = current_usage;
    peak_usage = 0;
    Matrix m1 = random_matrix(size, size);
    Matrix m2 = random_matrix(size, size);
    auto start = std::chrono::high_resolution_clock::now();
    algorithm(m1, m2);
    auto end = std::chrono::high_resolution_clock::now();
    int peak_algorithm_memory_usage = peak_usage - memory_usage;
    std::chrono::duration<double, std::milli> elapsed = end - start;
    return std::pair<int, int>(elapsed.count(), peak_algorithm_memory_usage);
}

int MAX_NAIVE_MULTIPLICATION_SIZE = 64;
Matrix strassen_recursive(const Matrix& A, const Matrix& B) {
    int n = A.rows;

    if (n <= MAX_NAIVE_MULTIPLICATION_SIZE) {
        return multiply_naive(A, B);
    }

    int k = n / 2;

    Matrix a11(k, k), a12(k, k), a21(k, k), a22(k, k);
    Matrix b11(k, k), b12(k, k), b21(k, k), b22(k, k);

    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            a11(i, j) = A(i, j);
            a12(i, j) = A(i, j + k);
            a21(i, j) = A(i + k, j);
            a22(i, j) = A(i + k, j + k);

            b11(i, j) = B(i, j);
            b12(i, j) = B(i, j + k);
            b21(i, j) = B(i + k, j);
            b22(i, j) = B(i + k, j + k);
        }
    }

    // P1 = (A11 + A22)(B11 + B22)
    Matrix p1 = strassen_recursive(add(a11, a22), add(b11, b22));
    // P2 = (A21 + A22)B11
    Matrix p2 = strassen_recursive(add(a21, a22), b11);
    // P3 = A11(B12 - B22)
    Matrix p3 = strassen_recursive(a11, subtract(b12, b22));
    // P4 = A22(B21 - B11)
    Matrix p4 = strassen_recursive(a22, subtract(b21, b11));
    // P5 = (A11 + A12)B22
    Matrix p5 = strassen_recursive(add(a11, a12), b22);
    // P6 = (A21 - A11)(B11 + B12)
    Matrix p6 = strassen_recursive(subtract(a21, a11), add(b11, b12));
    // P7 = (A12 - A22)(B21 + B22)
    Matrix p7 = strassen_recursive(subtract(a12, a22), add(b21, b22));

    Matrix C(n, n);
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            // C11 = P1 + P4 - P5 + P7
            C(i, j) = p1(i, j) + p4(i, j) - p5(i, j) + p7(i, j);
            // C12 = P3 + P5
            C(i, j + k) = p3(i, j) + p5(i, j);
            // C21 = P2 + P4
            C(i + k, j) = p2(i, j) + p4(i, j);
            // C22 = P1 - P2 + P3 + P6
            C(i + k, j + k) = p1(i, j) - p2(i, j) + p3(i, j) + p6(i, j);
        }
    }

    return C;
}

Matrix pad_matrix(const Matrix& A, int size) {
    if(A.rows == size && A.cols == size)
        return A;
    Matrix A_padded(size, size);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j)
            A_padded(i, j) = A(i, j);
    return A_padded;
}

Matrix unpad_matrix(const Matrix& A, int target_sizeX, int target_sizeY) {
    if(A.rows == target_sizeX && A.cols == target_sizeY)
        return A;
    Matrix A_unpadded(target_sizeX, target_sizeY);
    for (int i = 0; i < target_sizeX; ++i)
        for (int j = 0; j < target_sizeY; ++j)
            A_unpadded(i, j) = A(i, j);
    return A_unpadded;
}

Matrix strassen_multiply(const Matrix& A, const Matrix& B) {
    int max_dim = std::max({A.rows, A.cols, B.cols});

    int n = 1;
    while (n < max_dim) n *= 2;

    // Padding matrices to the size n by n
    Matrix A_padded(n, n), B_padded(n, n);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j)
            A_padded(i, j) = A(i, j);

    for (int i = 0; i < B.rows; ++i)
        for (int j = 0; j < B.cols; ++j)
            B_padded(i, j) = B(i, j);

    Matrix C_padded = strassen_recursive(A_padded, B_padded);

    // Cutting the result of the right size
    Matrix C(A.rows, B.cols);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < B.cols; ++j)
            C(i, j) = C_padded(i, j);

    return C;
}

Matrix winograd_multiply(const Matrix& A, const Matrix& B) {
    int N = A.rows;
    int M = A.cols;
    int P = B.cols;

    Matrix C(N, P);

    // Precalculating factiroals for rows
    std::vector<double> row_factor(N);
    for (int i = 0; i < N; ++i) {
        row_factor[i] = 0.0;
        for (int j = 0; j < M / 2; ++j) {
            row_factor[i] += A(i, 2 * j) * A(i, 2 * j + 1);
        }
    }

    // Precalculating factorials for columns
    std::vector<double> col_factor(P);
    for (int j = 0; j < P; ++j) {
        col_factor[j] = 0.0;
        for (int i = 0; i < M / 2; ++i) {
            col_factor[j] += B(2 * i, j) * B(2 * i + 1, j);
        }
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < P; ++j) {
            double sum = 0.0;
            for (int k = 0; k < M / 2; ++k) {
                sum += (A(i, 2 * k) + B(2 * k + 1, j)) * (A(i, 2 * k + 1) + B(2 * k, j));
            }
            C(i, j) = sum - row_factor[i] - col_factor[j];
        }
    }

    if (M % 2 != 0) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < P; ++j) {
                C(i, j) += A(i, M - 1) * B(M - 1, j);
            }
        }
    }

    return C;
}

void split_4x4(const Matrix& A, std::vector<std::vector<Matrix>>& blocks) {
    int new_n = A.rows / 4;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            blocks[i][j] = Matrix(new_n, new_n);
            for (int r = 0; r < new_n; ++r) {
                for (int c = 0; c < new_n; ++c) {
                    blocks[i][j](r, c) = A(i * new_n + r, j * new_n + c);
                }
            }
        }
    }
}

Matrix join_4x4(const std::vector<std::vector<Matrix>>& blocks, int n) {
    Matrix C(n, n);
    int new_n = n / 4;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const Matrix& block = blocks[i][j];
            for (int r = 0; r < new_n; ++r) {
                for (int c = 0; c < new_n; ++c) {
                    C(i * new_n + r, j * new_n + c) = block(r, c);
                }
            }
        }
    }
    return C;
}

Matrix winogradov_recursive_step(const Matrix& A, const Matrix& B) {
    int n = A.rows;

    if (n <= MAX_NAIVE_MULTIPLICATION_SIZE) {
        return multiply_naive(A, B);
    }

    int block_size = n / 4;
    std::vector<std::vector<Matrix>> A_blocks(4, std::vector<Matrix>(4, Matrix(block_size, block_size)));
    std::vector<std::vector<Matrix>> B_blocks(4, std::vector<Matrix>(4, Matrix(block_size, block_size)));

    split_4x4(A, A_blocks);
    split_4x4(B, B_blocks);

    // Winograd Inner Product, but for matrices ---

    // Row Factors for A (8 recursive multiplications)
    // row_factor[i] = A[i][0]*A[i][1] + A[i][2]*A[i][3]
    std::vector<Matrix> row_factors(4, Matrix(block_size, block_size));
    for(int i = 0; i < 4; ++i) {
        Matrix p1 = winogradov_recursive_step(A_blocks[i][0], A_blocks[i][1]);
        Matrix p2 = winogradov_recursive_step(A_blocks[i][2], A_blocks[i][3]);
        row_factors[i] = add(p1, p2);
    }

    // Col Factors for B (8 recursive multiplications)
    // col_factor[j] = B[0][j]*B[1][j] + B[2][j]*B[3][j]
    std::vector<Matrix> col_factors(4, Matrix(block_size, block_size));
    for(int j = 0; j < 4; ++j) {
        Matrix p1 = winogradov_recursive_step(B_blocks[0][j], B_blocks[1][j]);
        Matrix p2 = winogradov_recursive_step(B_blocks[2][j], B_blocks[3][j]);
        col_factors[j] = add(p1, p2);
    }

    // Core (32 recursive multiplications)
    std::vector<std::vector<Matrix>> C_blocks(4, std::vector<Matrix>(4, Matrix(block_size, block_size)));

    for(int i = 0; i < 4; ++i) {
        for(int j = 0; j < 4; ++j) {
            // (A[i][0] + B[1][j]) * (A[i][1] + B[0][j])
            Matrix t1 = winogradov_recursive_step(
                add(A_blocks[i][0], B_blocks[1][j]),
                add(A_blocks[i][1], B_blocks[0][j])
            );

            // (A[i][2] + B[3][j]) * (A[i][3] + B[2][j])
            Matrix t2 = winogradov_recursive_step(
                add(A_blocks[i][2], B_blocks[3][j]),
                add(A_blocks[i][3], B_blocks[2][j])
            );

            // C[i][j] = (t1 + t2) - row_factors[i] - col_factors[j]
            Matrix sum = add(t1, t2);
            C_blocks[i][j] = subtract(subtract(sum, row_factors[i]), col_factors[j]);
        }
    }

    return join_4x4(C_blocks, n);
}

Matrix winogradov_recursive_4x4(const Matrix& A, const Matrix& B) {
    int n = A.rows;
    int target_n = 4;
    while (target_n < n) target_n *= 4;
    if (target_n / 4 >= n && target_n != 4) target_n /= 4;
    while (target_n < std::max({A.rows, A.cols, B.cols})) target_n *= 4;

    Matrix A_pad = pad_matrix(A, target_n);
    Matrix B_pad = pad_matrix(B, target_n);

    Matrix C_pad = winogradov_recursive_step(A_pad, B_pad);

    return unpad_matrix(C_pad, A.rows, B.cols);
}

void test_different_algorithms(int min_size=64, int max_size=2048) {
    std::ofstream results("benchmark_results.csv");
    results << "Size,NaiveTime,NaiveMemory,StrassenTime,StrassenMemory,WinogradovTime,WinogradovMemory,WinogradovRecursiveTime,WinogradovRecursiveMemory\n";

    int size = min_size;
    while(size <= max_size) {
        std::cout << "Benchmarking size: " << size << "...";

        std::cout << "\n\tNaive...";
        auto [time_naive, memory_naive] = multiply_random_matrices(multiply_naive, size);
        std::cout << "done: time:" << time_naive << " memory: " << memory_naive << "\n\tStrassen...";
        auto [time_strassen, memory_strassen] = multiply_random_matrices(strassen_multiply, size);
        std::cout << "done: time:" << time_strassen << " memory: " << memory_strassen <<"\n\tWinograd...";
        auto [time_winogradov, memory_winogradov] = multiply_random_matrices(winograd_multiply, size);
        std::cout << "done: time:" << time_winogradov <<" memory: " << memory_winogradov << "\n\tWinograd recursive...";
        auto [time_winogradov_recursive, memory_winogradov_recursive] = multiply_random_matrices(winogradov_recursive_4x4, size);
        std::cout << "done: time:" << time_winogradov_recursive << " memory: " << memory_winogradov_recursive << "\n";

        results << size << "," << time_naive << "," << memory_naive << "," <<
            time_strassen << "," << memory_strassen << "," <<
                time_winogradov << "," << memory_winogradov << "," <<
            time_winogradov_recursive << "," << memory_winogradov_recursive << "\n";
        size *= 2;

        std::cout << "\n\n";
    }
    results.close();
}

void test_algorithm_for_different_switching_size(std::function<Matrix(Matrix, Matrix)> algorithm, std::string algorithm_name, int min_size=64, int max_size=2048) {
    std::ofstream results_time_strassen("optimal_" + algorithm_name +"_matrix_size_time.csv");
    std::ofstream results_memory_strassen("optimal" + algorithm_name + "_matrix_size_memory.csv");
    results_time_strassen << "Size,8,16,32,64,128,256,512,1024\n";
    results_memory_strassen << "Size,8,16,32,64,128,256,512,1024\n";
    int size = min_size;

    while(size <= max_size) {
        std::cout << "Benchmarking size: " << size << "...\n";
        results_time_strassen << size;
        results_memory_strassen << size;
        results_time_strassen << size;
        MAX_NAIVE_MULTIPLICATION_SIZE = 8;
        while(MAX_NAIVE_MULTIPLICATION_SIZE <= 1024) {
            std::cout << "\tmax naive multiplication matrix: " << MAX_NAIVE_MULTIPLICATION_SIZE << "...";
            auto [time_strassen, memory_strassen] = multiply_random_matrices(strassen_multiply, size);
            std::cout << "done time:" << time_strassen << " memory: " << memory_strassen << std::endl;
            MAX_NAIVE_MULTIPLICATION_SIZE *= 2;
            results_time_strassen << "," << time_strassen;
            results_memory_strassen << "," << memory_strassen;
        }
        std::cout << "\n\n";
        results_time_strassen << "\n";
        results_memory_strassen << "\n";
        size *= 2;
    }
    results_time_strassen.close();
    results_memory_strassen.close();
}

int main() {
    test_different_algorithms();
    test_algorithm_for_different_switching_size(strassen_multiply, "Strassen");
    test_algorithm_for_different_switching_size(winogradov_recursive_4x4, "WinogradovRecursive");
    return 0;
}