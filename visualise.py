import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('./cmake-build-debug/benchmark_results.csv')

# Comparing time of work of different algorithms
plt.figure(figsize=(10, 6))

plt.plot(df['Size'], df['NaiveTime'], label='Naive $O(N^3)$', marker='o')
plt.plot(df['Size'], df['StrassenTime'], label='Strassen $O(N^{2.81})$', marker='s')
plt.plot(df['Size'], df['WinogradovTime'], label='Winogradov $O(N^{3})$', marker='v')
plt.plot(df['Size'], df['WinogradovRecursiveTime'], label='Winogradov (recursive) $O(N^{2.79})$', marker='o')

#plt.xscale('log', base=2)
#plt.yscale('log')

plt.xlabel('Matrix Size (N x N)')
plt.ylabel('Time (seconds)')
plt.title('Time of work of different algorithms for different sizes of matrices')
plt.legend()
plt.grid(True, which="both", alpha=0.5)

plt.savefig('time_performance_graph.png')
plt.show()


# Comparing memory usage of different algorithms
plt.figure(figsize=(10, 6))

plt.plot(df['Size'], df['NaiveMemory'], label='Naive $O(N^3)$', marker='o')
plt.plot(df['Size'], df['StrassenMemory'], label='Strassen $O(N^{2.81})$', marker='s')
plt.plot(df['Size'], df['WinogradovMemory'], label='Winogradov $O(N^{3})$', marker='v')
plt.plot(df['Size'], df['WinogradovRecursiveMemory'], label='Winogradov (recursive) $O(N^{2.79})$', marker='o')

plt.xlabel('Matrix Size (N x N)')
plt.ylabel('Memory (bytes)')
plt.title('Memory usage of different algorithms for different sizes of matrices')
plt.legend()
plt.grid(True, which="both", alpha=0.5)

plt.savefig('memory_performance_graph.png')
plt.show()
