import os
import numpy as np

if not os.path.exists('./npydata'):
    os.makedirs('./npydata')

'''Please set your dataset path'''
try:
    qnrftrain_path = r"D:\UCF-QNRF_ECCV18\UCF-QNRF_ECCV18\Train"
    qnrftest_path = r"D:\UCF-QNRF_ECCV18\UCF-QNRF_ECCV18\Test"

    # Generate train list
    train_list = []
    for filename in os.listdir(qnrftrain_path):
        if filename.lower().endswith('.jpg'):
            train_list.append(os.path.join(qnrftrain_path, filename))
    train_list.sort()
    np.save(r'D:\UCF-QNRF_ECCV18\UCF-QNRF_ECCV18\train_list.npy', train_list)

    # Generate test list
    test_list = []
    for filename in os.listdir(qnrftest_path):
        if filename.lower().endswith('.jpg'):
            test_list.append(os.path.join(qnrftest_path, filename))
    test_list.sort()
    np.save(r"D:\UCF-QNRF_ECCV18\UCF-QNRF_ECCV18\test_list.npy", test_list)

    print("Generated UCF-QNRF image list successfully:", len(train_list), "train images and", len(test_list), "test images")
except Exception as e:
    print("The UCF-QNRF dataset path is wrong. Please check your path.")
    print("Error:", e)
