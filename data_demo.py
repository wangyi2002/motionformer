import pickle

path = "data/motion3d/H36M-243/test/00000000.pkl"

with open(path, "rb") as f:
    data = pickle.load(f)

print("整个 pkl 的类型:", type(data))
print("keys:", data.keys())

for key, value in data.items():
    print(f"\n{key}")
    print("type :", type(value))
    print("shape:", value.shape)
    print("dtype:", value.dtype)