import matplotlib.pyplot as plt

# دخلّي البيانات اللي جربتيها بنفسك هنا
processes = [1, 2, 4, 8]
times = [0.0102, 0.0063, 0.0029, 0.0016]  

plt.figure(figsize=(8, 5))
plt.plot(processes, times, marker='o', linestyle='-', color='blue')

plt.title("Performance vs Number of Processes")
plt.xlabel("Number of MPI Processes")
plt.ylabel("Execution Time (seconds)")
plt.xticks(processes)
plt.grid(True)
plt.tight_layout()
plt.savefig("performance_chart.png")  # تحفظ الصورة
plt.show()

#mpiexec -n 4 python tasks/performance.py