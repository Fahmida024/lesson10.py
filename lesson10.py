import cv2

capt=cv2.VideoCapture('carvideo.mp4')
carcas=cv2.CascadeClassifier('cars.xml')
while True:
    ret, frames=capt.read()
    grey=cv2.cvtColor(frames,cv2.COLOR_BGR2GRAY)
    cars=carcas.detectMultiScale(grey,1.1, 1)
    for (x,y,w,h) in cars:
        cv2.rectangle(frames,(x,y), (x+w,y+h), (255,0,255),1)
    cv2.imshow('cars', frames)
    if cv2.waitKey(33)==27:
        break
cv2.destroyAllWindows()

