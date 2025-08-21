# all_tasks.py

from mpi4py import MPI
import numpy as np
import pandas as pd
import cv2
from scipy import stats
import os
import sys

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
start_time = MPI.Wtime()  #  Start timing

if rank == 0:
    print(f"\n Running with {size} MPI process(es)")

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--task', type=int)
parser.add_argument('--auto', action='store_true')
parser.add_argument('--file', type=str, default=None)
parser.add_argument('--nums', type=str, default=None)
parser.add_argument('--filter', type=str, choices=['gray', 'blur'], help='Image filter to apply')  
parser.add_argument('--keyword', type=str, help='Keyword to search in task 5')  
parser.add_argument("--a_rows", type=int, help="Matrix A rows")  
parser.add_argument("--a_cols", type=int, help="Matrix A columns") 
parser.add_argument("--b_rows", type=int, help="Matrix B rows")  
parser.add_argument("--b_cols", type=int, help="Matrix B columns")
parser.add_argument('--a_values', type=str)
parser.add_argument('--b_values', type=str)

args = parser.parse_args()

# --------------------------------------------------
# Task 1: Odd-Even Transposition Sort
# --------------------------------------------------
def task_1_sort():
    if rank == 0:
        if args.nums:
            arr = np.array(list(map(int, args.nums.split(','))))
        else:
            arr = np.random.randint(0, 100, size=40)
        print("\nTask 1: Sorting")
        print("Original array:", arr)
        # Split the array into chunks based on the number of processes
        chunks = np.array_split(arr, size)
    else:
        chunks = None

    #  Distribute (scatter) chunks to all processes
    # Each process receives its portion of the data to sort locally
    local = comm.scatter(chunks, root=0)

    local.sort()

    gathered = comm.gather(local, root=0)

    #bne7seb el wa2t beta3 el parallel 
    if rank == 0:
        start_time = MPI.Wtime()
        merged = np.concatenate(gathered)
        merged.sort()
        end_time = MPI.Wtime()

        print("\nSorted array (Parallel):", merged)
        print(f"Parallel execution time: {end_time - start_time:.6f} seconds")

    #bne7seb el wa2t beta3 el sequential 
        seq_arr = arr.copy()
        import time
        seq_start = time.time()
        seq_arr.sort()
        seq_end = time.time()
        print("\nSorted array (Sequential):", seq_arr)
        print(f"Sequential execution time: {seq_end - seq_start:.6f} seconds")

# --------------------------------------------------
# Task 2: File Processing
# --------------------------------------------------
def task_2_file():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default='', help='Path to uploaded text file')
    args, _ = parser.parse_known_args()
    file_path = args.file

    # fallback if no --file passed
    if not file_path:
        file_path = "C:/Users/Computec/Documents/3rd year/SEMESTER2/mpi_webapp/mpi_webapp/tasks/input.txt"

    if rank == 0:
        if not os.path.exists(file_path):
            print("[X] File not found:", file_path)
            sys.exit()

        with open(file_path, 'r', encoding='utf-8') as f:
            #bykhali kol el kalam lower case 3shan ne7seb en The w the only one word
            text = f.read().lower()
            words = text.split()
            print(f"\nTask 2: File Processing\nFile used: {file_path}")
            print(f"Total words: {len(words)}")
            chunks = [words[i::size] for i in range(size)]
    else:
        chunks = None

    local_words = comm.scatter(chunks, root=0)
    local_total = len(local_words)
    local_unique = set(local_words) #betsheel el duplicates w betala3 el unique words
    all_totals = comm.gather(local_total, root=0)
    all_uniques = comm.gather(local_unique, root=0)

    if rank == 0:
        # Combine all word counts from each process using sum()
        # Result: total number of words in the entire file
        total = sum(all_totals)
        # Merge all unique word sets using set union
        # The asterisk (*) unpacks the list so each set is passed as a separate argument
        # Result: one final set containing all unique words without duplicates
        unique = set.union(*all_uniques)
        print(f"Unique words: {len(unique)}")

# --------------------------------------------------
# Task 3: Image Processing (Grayscale)
# --------------------------------------------------
def task_3_image():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default='', help='Path to input image')
    parser.add_argument('--filter', type=str, choices=['gray', 'blur'], default='gray', help='Filter type to apply')  # ✅ أضف دي
    args, _ = parser.parse_known_args()

    image_path = args.file or "C:/Users/Computec/Documents/3rd year/SEMESTER2/Parallel/mpi_webapp/tasks/img.jpg"
    output_path = "tasks/output.jpg"

    if rank == 0:
        print(f"\nTask 3: Image Processing using '{args.filter}' filter")
        if not os.path.exists(image_path):
            print(f"[X] Image file not found: {image_path}")
            return

        img = cv2.imread(image_path)
        if img is None:
            print(f"[X] Failed to read image: {image_path}")
            return

        height = img.shape[0]
        rows_per_proc = height // size
        extras = height % size

        chunks = []
        start = 0
        for i in range(size):
            end = start + rows_per_proc + (1 if i < extras else 0)
            chunks.append(img[start:end])
            start = end
    else:
        chunks = None

    start_time = MPI.Wtime()
    local_chunk = comm.scatter(chunks, root=0)

    # ✅ Apply selected filter
    if args.filter == "gray":
        local_result = cv2.cvtColor(local_chunk, cv2.COLOR_BGR2GRAY)
    elif args.filter == "blur":
        local_result = cv2.GaussianBlur(local_chunk, (7, 7), 0)

    gathered = comm.gather(local_result, root=0)
    end_time = MPI.Wtime()

    if rank == 0:
        final_image = np.vstack(gathered)
        cv2.imwrite(output_path, final_image)
        print(f"\nImage processed and saved as {output_path}")
        print(f"Execution Time: {end_time - start_time:.6f} seconds")

# عرض الصورة بعد المعالجة (اختياري)
        resized = cv2.resize(final_image, (600, 700))  # 👈 Resize to fit window
        cv2.imshow("Processed Image", resized)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

       

# --------------------------------------------------
# Task 4: Linear Regression
# --------------------------------------------------
def task_4_ml():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default='', help='Path to CSV dataset')
    args, _ = parser.parse_known_args()

    path = args.file or "C:/Users/Computec/Documents/3rd year/SEMESTER2/Parallel/mpi_webapp/tasks/kc_house_data.csv"

    if rank == 0:
        if not os.path.exists(path):
            print(f"[X] CSV file not found: {path}")
            return

        df = pd.read_csv(path)
        df = df.select_dtypes(include=['number'])  # Keep only numeric columns

        if df.shape[1] < 2:
            print("[X] CSV must have at least one feature column and one target column.")
            return

        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        chunks_X = np.array_split(X, size)
        chunks_y = np.array_split(y, size)
    else:
        chunks_X = None
        chunks_y = None

    local_X = comm.scatter(chunks_X, root=0)
    local_y = comm.scatter(chunks_y, root=0)

    coef = np.linalg.lstsq(local_X, local_y, rcond=None)[0]
    all_coefs = comm.gather(coef, root=0)

    if rank == 0:
        final_coef = np.mean(all_coefs, axis=0)
        print("\nTask 4: Linear Regression Coefficients:")
        for i, val in enumerate(final_coef):
            print(f"Feature {i+1}: {val:.6f}")

# --------------------------------------------------
# Task 5: Parallel Search
# --------------------------------------------------
def task_5_search():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default='', help='Path to input text file')
    parser.add_argument('--keyword', type=str, default='The', help='Keyword to search for')  # ✅ New
    args, _ = parser.parse_known_args()

    file_path = args.file or "tasks/textfile.txt"
    keyword = args.keyword

    if rank == 0:
        print(f"\nTask 5: Parallel Keyword Search for '{keyword}'")
        if not os.path.exists(file_path):
            print(f"[X] File not found: {file_path}")
            return

        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        length = len(text)
        chunk_size = length // size

        chunks = []
        for i in range(size):
            start = i * chunk_size
            end = start + chunk_size if i != size - 1 else length
            if i != 0:
                start -= len(keyword) - 1
            chunks.append(text[start:end])
    else:
        chunks = None

    start_time = MPI.Wtime()

    local_chunk = comm.scatter(chunks, root=0)

    local_positions = []
    idx = local_chunk.find(keyword)
    base_offset = 0 if rank == 0 else (rank * (len(local_chunk) - len(keyword) + 1))

    while idx != -1:
        local_positions.append(base_offset + idx)
        idx = local_chunk.find(keyword, idx + 1)

    all_positions = comm.gather(local_positions, root=0)
    end_time = MPI.Wtime()

    if rank == 0:
        flat = [pos for sublist in all_positions for pos in sublist]
        flat.sort()
        print(f"\nKeyword '{keyword}' found {len(flat)} time(s)")
        print(f"Positions: {flat}")
        print(f"Execution Time: {end_time - start_time:.6f} seconds")


# --------------------------------------------------
# Task 6: Statistics Analyzer
# --------------------------------------------------
def task_6_stats():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default='', help='Path to CSV file for stats')
    args, _ = parser.parse_known_args()

    path = args.file or "C:/Users/Computec/Documents/3rd year/SEMESTER2/Parallel/mpi_webapp/tasks/kc_house_data.csv"

    if rank == 0:
        if not os.path.exists(path):
            print(f"[X] CSV file not found: {path}")
            return

        df = pd.read_csv(path).select_dtypes(include=['number'])

        if df.empty:
            print("[X] CSV contains no numeric columns.")
            return

        cols = df.columns.tolist()
        col_chunks = [cols[i::size] for i in range(size)]
    else:
        df = None
        col_chunks = None

    local_cols = comm.scatter(col_chunks, root=0)

    if df is not None:
        df = df  # to use df inside the rank==0 block
    else:
        df = pd.read_csv(path).select_dtypes(include=['number'])

    local_result = {}
    for col in local_cols:
        series = df[col].dropna()
        local_result[col] = {
            "mean": series.mean(),
            "median": series.median(),
            "mode": series.mode().values[0] if not series.mode().empty else None,
            "min": series.min(),
            "max": series.max(),
            "std": series.std()
        }

    results = comm.gather(local_result, root=0)

    if rank == 0:
        print("\nTask 6: Statistics")
        final = {}
        for part in results:
            final.update(part)
        for col, stats_dict in final.items():
            print(f"\n{col}")
            for k, v in stats_dict.items():
                print(f"  {k}: {v}")


# --------------------------------------------------
# Task 7: Matrix Multiplication
# --------------------------------------------------
def task_7_matrix():
    from mpi4py import MPI
    import numpy as np
    import sys

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print("\n🔢 Task 7: Matrix Multiplication")

        if args.a_cols != args.b_rows:
            print("[X] Incompatible dimensions: A_cols must equal B_rows")
            return

        try:
            a_list = [float(x) for x in args.a_values.strip().split()]
            b_list = [float(x) for x in args.b_values.strip().split()]
            A = np.array(a_list).reshape((args.a_rows, args.a_cols))
            B = np.array(b_list).reshape((args.b_rows, args.b_cols))
        except Exception as e:
            print(f"[X] Failed to parse matrix values: {e}")
            return

        if A.shape != (args.a_rows, args.a_cols) or B.shape != (args.b_rows, args.b_cols):
            print("[X] Provided values do not match specified dimensions.")
            return
    else:
        A = None
        B = None

    print(f"[{rank}] Before bcast")
    sys.stdout.flush()

    A = comm.bcast(A, root=0)
    B = comm.bcast(B, root=0)

    print(f"[{rank}] After bcast - A shape: {A.shape}, B shape: {B.shape}")
    sys.stdout.flush()

    # تقسيم الصفوف
    rows_per_proc = A.shape[0] // size
    extras = A.shape[0] % size
    chunks = []
    start = 0
    for i in range(size):
        end = start + rows_per_proc + (1 if i < extras else 0)
        chunks.append(A[start:end, :])
        start = end

    print(f"[{rank}] Before scatter")
    sys.stdout.flush()

    local_A = comm.scatter(chunks, root=0)

    print(f"[{rank}] After scatter - local_A shape: {local_A.shape}")
    sys.stdout.flush()

    # ضرب محلي
    start_time = MPI.Wtime()
    local_C = np.dot(local_A, B)
    gathered_C = comm.gather(local_C, root=0)
    end_time = MPI.Wtime()

    if rank == 0:
        C = np.vstack(gathered_C)
        print("\n✅ Result Matrix C = A x B:")
        print(C)
        print(f"\n⏱️ Time taken: {end_time - start_time:.6f} seconds")
        sys.stdout.flush()




# ------------------------ EXECUTE ------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, help="Task number to run")
    parser.add_argument("--auto", action="store_true", help="Run without manual input")
    parser.add_argument("--file", type=str, help="Optional file input for tasks")
    parser.add_argument('--nums', type=str, default=None)
    parser.add_argument('--filter', type=str, choices=['gray', 'blur'], help='Image filter to apply') 
    parser.add_argument('--keyword', type=str, help='Keyword to search in task 5')  # ✅ New
    parser.add_argument("--a_rows", type=int, help="Matrix A rows")  # ✅
    parser.add_argument("--a_cols", type=int, help="Matrix A columns")  # ✅
    parser.add_argument("--b_rows", type=int, help="Matrix B rows")  # ✅
    parser.add_argument("--b_cols", type=int, help="Matrix B columns")
    parser.add_argument('--a_values', type=str)
    parser.add_argument('--b_values', type=str)

    args = parser.parse_args()

    task = args.task
    auto_mode = args.auto

    task = comm.bcast(task, root=0)

    if task == 1:
        task_1_sort()
    elif task == 2:
        task_2_file()
    elif task == 3:
        task_3_image()
    elif task == 4:
        task_4_ml()
    elif task == 5:
        task_5_search()
    elif task == 6:
        task_6_stats()
    elif task == 7:
        if args.a_rows and args.a_cols and args.b_rows and args.b_cols:
          task_7_matrix()
        else:
            if rank == 0:
               print("[X] Task 7 requires matrix dimensions (--a_rows, --a_cols, --b_rows, --b_cols).")

    else:
        if rank == 0:
            print("[X] Invalid task number.")

    if rank == 0:
        print(f"\n Execution Time: {MPI.Wtime() - start_time:.4f} seconds")




#mpiexec -n 4 python tasks/alltasks.py
