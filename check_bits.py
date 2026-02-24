import cv2
import numpy as np

def compare_lsb(clean_path, stego_path):
    # Read images
    clean_img = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    stego_img = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)
    
    # Extract LSB (bit 0)
    clean_lsb = (clean_img & 1) * 255
    stego_lsb = (stego_img & 1) * 255
    
    # Put them side by side
    comparison = np.hstack((clean_lsb, stego_lsb))
    
    # Save the result for your report
    cv2.imwrite('lsb_comparison.png', comparison)
    
    # Show it
    cv2.imshow("LSB Comparison: Left (Clean) vs Right (Stego)", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Run it on your first pair
compare_lsb('data/train/clean/boss_0.png', 'data/train/stego/boss_0.png')
