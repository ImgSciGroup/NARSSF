import cv2
import linecache
import random
#paviau随机选择样本
# img = cv2.imread("..\data\paviaU\pavaiU_gt.bmp")
#
# M0directgroup1,M0directgroup2,M0directgroup3,M0directgroup4,M0directgroup5,M0directgroup6,M0directgroup7,M0directgroup8,M0directgroup9 = [[] for x in range(9)]#放坐标[x,y]
#
# for i in range(1, 10):
#     for j in range(img.shape[0]):
#         for k in range(img.shape[1]):
#
#             if int(img[j,k,0]) == i:
#                 locals()['M0directgroup{0}'.format(i)].append([j,k])
# # for i in range(1,14):
# #     print(len(locals()['M0directgroup{0}'.format(i)]))
# with open('..\data\TrainSample2\paviau2.txt', 'w') as train:
#     for i in range(1,10):
#         for j in range(500):
#             randomnumber = random.randint(0, len(locals()['M0directgroup{0}'.format(i)])-1)
#             seed = locals()['M0directgroup{0}'.format(i)][randomnumber]
#             height = seed[0]
#             width = seed[1]
#             train.write('%d,%d,%d'%(i,height,width)+'\n')
#
# train.close()

# #Scale32选择样本
# img = cv2.imread("..\data\Scale32\Scale32_GT.bmp")
#
# M0directgroup1,M0directgroup2,M0directgroup3,M0directgroup4,M0directgroup5,M0directgroup6 = [[] for x in range(6)]#放坐标[x,y]
#
# for i in range(1, 7):
#     for j in range(img.shape[0]):
#         for k in range(img.shape[1]):
#
#             if int(img[j,k,0]) == i:
#                 locals()['M0directgroup{0}'.format(i)].append([j,k])
# # for i in range(1,14):
# #     print(len(locals()['M0directgroup{0}'.format(i)]))
# with open('..\data\TrainSample2\Scale32.txt', 'w') as train:
#     for i in range(1,7):
#         for j in range(50):
#             randomnumber = random.randint(0, len(locals()['M0directgroup{0}'.format(i)])-1)
#             seed = locals()['M0directgroup{0}'.format(i)][randomnumber]
#             height = seed[0]
#             width = seed[1]
#             train.write('%d,%d,%d'%(i,height,width)+'\n')
#
# train.close()


#ZH3选择样本
img = cv2.imread("..\..\data\Paviac\PaviaC_gt.bmp")

M0directgroup1,M0directgroup2,M0directgroup3,M0directgroup4,M0directgroup5,M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9  = [[] for x in range(9)]#放坐标[x,y]

for i in range(1, 10):
    for j in range(img.shape[0]):
        for k in range(img.shape[1]):

            if int(img[j,k,0]) == i:
                locals()['M0directgroup{0}'.format(i)].append([j,k])
# for i in range(1,14):
#     print(len(locals()['M0directgroup{0}'.format(i)]))
with open('..\..\data\TrainSample2\Paviac\Paviau_50.txt', 'w') as train:
    for i in range(1,10):
        for j in range(50):
            randomnumber = random.randint(0, len(locals()['M0directgroup{0}'.format(i)])-1)
            seed = locals()['M0directgroup{0}'.format(i)][randomnumber]
            height = seed[0]
            width = seed[1]
            train.write('%d,%d,%d'%(i,height,width)+'\n')

train.close()