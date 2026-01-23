import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('./cmake-build-debug/benchmark_results.csv')

plt.figure(figsize=(10, 6))

plt.plot(df['Size'], df['Naive'], label='Naive $O(N^3)$', marker='o')
plt.plot(df['Size'], df['Strassen'], label='Strassen $O(N^{2.81})$', marker='s')
plt.plot(df['Size'], df['Winogradov'], label='Winogradov $O(N^{3})$', marker='v')
plt.plot(df['Size'], df['WinogradovRecursive'], label='Winogradov (recursive) $O(N^{2.79})$', marker='o')

#plt.xscale('log', base=2)
#plt.yscale('log')

plt.xlabel('Matrix Size (N x N)')
plt.ylabel('Time (seconds)')
plt.title('Matrix Multiplication Performance Comparison')
plt.legend()
plt.grid(True, which="both", alpha=0.5)

plt.savefig('performance_graph.png')
plt.show()
