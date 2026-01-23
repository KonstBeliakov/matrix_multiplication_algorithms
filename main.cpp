#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <functional>
#include <chrono>
#include <fstream>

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

// returns time of multiplication in milliseconds)
int multiply_random_matrices(const std::function<Matrix(Matrix, Matrix)>& algorithm, int size) {
    Matrix m1 = random_matrix(size, size);
    Matrix m2 = random_matrix(size, size);
    auto start = std::chrono::high_resolution_clock::now();
    algorithm(m1, m2);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;
    return elapsed.count();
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



int main() {
    std::ofstream results("benchmark_results.csv");
    results << "Size,Naive,Strassen,Vinogradov\n";

    int size = 2;
    for(int i = 0; i < 9; i++) {
        std::cout << "Benchmarking size: " << size << "...";

        double time_naive = multiply_random_matrices(multiply_naive, size);
        double time_strassen = multiply_random_matrices(strassen_multiply, size);
        double time_vinogradov = multiply_random_matrices(winograd_multiply, size);

        results << size << "," << time_naive << "," << time_strassen << "," << time_vinogradov << "\n";
        size *= 2;

        std::cout << "done" << std::endl;
    }
    results.close();
    return 0;
}