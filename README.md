### Summary
This project is about comparing different algorithms for matrix multiplication in different conditions (different sizes of matrices, different times for switching to the naive algorithms)
### Algorithms that we will compare
- **Naive algorithm** (just iterating through elements in three sycles). works is $O(n^3)$
- **Strassen algorithm** Works is $O(n^{\log_2 7})$. Dividing our matrices in 4 piees and making 7 matrix multiplications (instead of 8 for naive algorithm). Each multiplication of smaller matrices is handled by the same algorithm recursively.
- **Winogradov algorithm** Works is $O(n^3)$
- **Winogradov recursive algorithm** Works is $O(n^2.79)$. Dividing our matrices in 16 pieces and making 48 matrix multiplications (instead of 64 for naive algorithm). Each multiplication of smaller matrices are handled with the same algorithm recursively.
### Comparing time of work of different algorithms
![time_performance](./data/time_performance_graph.png)
- For Winogradov recursive algorithm time is optimal only if size of the matrix is a power of 4 (so we can see that for sizes of matrises 512 and 1024 algorithm works approximately the same time).
- Strassen and Winogradov (recursive) algorithms are starting to win the naive implementation starting from size 1024 (For smaller matrices it is better to use naive algorithm)
### Comparing memory usage of different algorithms
![memory_performance](./data/memory_performance_graph.png)
- Winogradov (not recursive) and naive algorithm gives almost the same memory consumption (because they store just two matrices and result, without additional data)
- Strassen algorithm uses approximately twice more memory than naive algorithm, but this is justified by the higher speed of the algorithm
- Winogradow algorithm seems the most promising so far: even though it using less memory for big matrices than Strassen, it is faster than this algorithm (if size of matrix is at least 1024 and is a power of 4)
### Finding the optimal matrix size for switching to naive algorithm for Strassen algorithm
For small sizes of a matrix it will be better to use naiver algorithm instead of Strassen. Therefore it is a good idea to find the optimal size of a matrix for switching to naive algorithm in the recursion of Strassen algorithm. 
![strassen_time_thresholds.png](./data/strassen_time_thresholds.png)!
- We can see that the optimal size for switching to the naive algorithm from Strassen algorithm is 64
- For bigger sizes of matrices switching to the naive algorithm at the end has less impact (only around 2 persent for 1024x1024)
![strassen_memory_thresholds.png](./data/strassen_memory_thresholds.png)

### Finding the optimal matrix size for switching to naive algorithm for Winogradov algorithm
We can do the same for Winogradov recursive algorithm:
![w1](./data/winogradov_time_thresholds.png)
- For big matrices the optimal size for switching to the naive algorithm from Winogradov recursive algorithm is 64
![w2](./data/winogradov_memory_thresholds.png)


You can see the raw data in csv files in folder data

Thank you for your interest in my project!