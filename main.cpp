#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <functional>
#include <chrono>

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

int main() {
    //matrix_multiplication_test();
    std::cout << multiply_random_matrices(multiply_naive, 128);
}