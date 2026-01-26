import pandas as pd
import matplotlib.pyplot as plt

folder = './data'

df = pd.read_csv(f'{folder}/benchmark_results.csv')

# Comparing time of work of different algorithms
plt.figure(figsize=(10, 6))

plt.plot(df['Size'], df['NaiveTime'], label='Naive $O(N^3)$', marker='o')
plt.plot(df['Size'], df['StrassenTime'], label='Strassen $O(N^{2.81})$', marker='s')
plt.plot(df['Size'], df['WinogradovTime'], label='Winogradov $O(N^{3})$', marker='v')
plt.plot(df['Size'], df['WinogradovRecursiveTime'], label='Winogradov (recursive) $O(N^{2.79})$', marker='o')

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


def compare_switching_sizes_for_strassen_algorithm(title, xlabel, ylabel, csv_filename, saving_filename=None):
    df = pd.read_csv(csv_filename, index_col='Size')

    df_normalized = df.div(df['8'], axis=0)

    plt.figure(figsize=(12, 7), dpi=100)

    markers = ['o', 's', '^', 'D', 'v']

    for i, (size, row) in enumerate(df_normalized.iterrows()):
        plt.plot(
            row.index.astype(int),
            row.values,
            marker=markers[i % len(markers)],
            label=f'Matrix {size}x{size}',
            linewidth=2,
            markersize=8
        )

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)

    plt.xscale('log', base=2)
    plt.xticks(df.columns.astype(int), df.columns)

    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend(title="Matrix size", fontsize=10)
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.3)

    plt.tight_layout()
    if saving_filename is not None:
        plt.savefig(saving_filename)
    plt.show()

# Finding optimal switching size for Strassen algorithm
compare_switching_sizes_for_strassen_algorithm(
    title='Working time of Strassen algorithm for different switch time',
    xlabel='Threshold for transition to naive algorithm',
    ylabel='Time (compared to time with switch size of 8)',
    csv_filename=f'{folder}/optimal_Strassen_matrix_size_time.csv',
    saving_filename='data/strassen_time_thresholds.png')

compare_switching_sizes_for_strassen_algorithm(
    title='Memory usage of Strassen algorithm for different switch size',
    xlabel='Threshold for transition to naive algorithm',
    ylabel='Time (compared to time with switch size of 8)',
    csv_filename=f'{folder}/optimalStrassen_matrix_size_memory.csv',
    saving_filename='data/strassen_memory_thresholds.png')

# Finding optimal switching size for Winogradov algorithm
compare_switching_sizes_for_strassen_algorithm(
    title='Working time of Winogradov algorithm for different switch time',
    xlabel='Threshold for transition to naive algorithm',
    ylabel='Time (compared to time with switch size of 8)',
    csv_filename=f'{folder}/optimal_WinogradovRecursive_matrix_size_time.csv',
    saving_filename='data/winogradov_time_thresholds.png')

compare_switching_sizes_for_strassen_algorithm(
    title='Memory usage of Winogradov algorithm for different switch size',
    xlabel='Threshold for transition to naive algorithm',
    ylabel='Time (compared to time with switch size of 8)',
    csv_filename=f'{folder}/optimalWinogradovRecursive_matrix_size_memory.csv',
    saving_filename='data/winogradov_memory_thresholds.png')
