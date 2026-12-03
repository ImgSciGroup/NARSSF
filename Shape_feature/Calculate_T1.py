import cv2
import linecache
import math
import numpy as np

def Get_intrinal_sample(Path, Classnumber):
    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6 = [[] for x in range(Classnumber)]  # 放坐标[x,y]

    trainsample = []
    traintxt = open(Path, 'r')
    txtnumber = len(traintxt.readline())
    with open(Path, 'r') as train:
        for j in range(1, len(open(Path).readlines()) + 1):
            lindata = linecache.getline(Path, j)
            data_label, data_x, data_y = int(lindata.split(',')[0]), int(lindata.split(',')[1]), int(lindata.split(',')[2])
            locals()['M0directgroup{0}'.format(data_label)].append([data_x, data_y])
    return M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6



if __name__ == '__main__':
    img = cv2.imread("..\..\..\data\Scale32\Scale32.bmp")
    Gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    path = '..\..\..\data\TrainSample2\Scale32_1.txt'

    classnumber = 6
    Graylevel1, Graylevel2, Graylevel3, Graylevel4, Graylevel5, Graylevel6 = [[] for x in range(classnumber)]

    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6 = Get_intrinal_sample(path, classnumber)
    std = []
    for i in range(classnumber):

        for j in range(len(locals()['M0directgroup{}'.format(i+1)])):
            x = locals()['M0directgroup{}'.format(i+1)][j][0]
            y = locals()['M0directgroup{}'.format(i+1)][j][1]
            locals()['Graylevel{}'.format(i+1)].append(Gray_img[x,y])
        print(np.mean(locals()['Graylevel{}'.format(i+1)]), np.min(locals()['Graylevel{}'.format(i+1)]), np.max(locals()['Graylevel{}'.format(i+1)]), np.std(locals()['Graylevel{}'.format(i+1)]))
        std.append(np.mean(locals()['Graylevel{}'.format(i+1)]))
    print(np.std(std))

