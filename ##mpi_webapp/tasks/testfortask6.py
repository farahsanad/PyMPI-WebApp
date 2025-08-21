import pandas as pd

df = pd.read_csv("C:/Users/Computec/Documents/3rd year/SEMESTER2/Parallel/mpi_webapp/tasks/kc_house_data.csv")
print(df["sqft_basement"].describe())
print(df["sqft_basement"].median())
print(df["sqft_basement"].value_counts().head())

# mpiexec -n 4 python tasks/test.py