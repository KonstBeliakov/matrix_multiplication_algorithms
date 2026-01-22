#include <iostream>
#include <vector>
#include <stdexcept>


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

#include <iostream>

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

int main() {
    matrix_multiplication_test();
}