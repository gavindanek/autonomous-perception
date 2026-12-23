import numpy as np
import cv2

# Load image of a driving scene from data/ directory
image = cv2.imread("data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data/0000000000.png")

# Check whether the image loaded successfully
if image is None:
    print("Image not found")
else:
    print("Success!")
    print("Image dimensions:", image.shape)
    print("Data type:", image.dtype)
    print("Total elements:", image.size)
    print("Memory consumption:", image.nbytes)
    cv2.imshow("KITTI Driving Scene", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

