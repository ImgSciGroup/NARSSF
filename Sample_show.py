import cv2
import linecache
img = cv2.imread("..\..\data\Scale32\Scale32.bmp")

path = '..\..\data\TrainSample2\Scale32.txt'
trainsample = []
traintxt = open(path, 'r')
txtnumber = len(traintxt.readline())
with open(path, 'r') as train:
    for j in range(1, len(open(path).readlines()) + 1):
        lindata = linecache.getline(path, j)
        data_label, data_x, data_y = int(lindata.split(',')[0]), int(lindata.split(',')[1]), int(lindata.split(',')[2])
        if data_label ==1:
            cv2.circle(img, (data_y, data_x), 2, (120, 120, 120))
        if data_label ==2:
            cv2.circle(img, (data_y, data_x), 2, (0, 255, 0))
        if data_label ==3:
            cv2.circle(img, (data_y, data_x), 2, (0, 70, 152))
        if data_label ==4:
            cv2.circle(img, (data_y, data_x), 2, (60, 60, 60))
        if data_label ==5:
            cv2.circle(img, (data_y, data_x), 2, (0, 64, 0))
        if data_label ==6:
            cv2.circle(img, (data_y, data_x), 2, (177, 94, 54))

cv2.imwrite("..\..\Experiment1_Ourmethod\Scale32\Sampleimg.png", img)

