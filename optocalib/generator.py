import cv2
import numpy as np

def generate_calibration_card(filename: str = "calibration_card.png", width: int = 820, height: int = 360):
    """Generates a printable calibration mat with 4 ArUco markers and a white reference strip."""
    card = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(card, (25, 70), (105, height - 70), (245, 245, 245), -1)
    cv2.rectangle(card, (25, 70), (105, height - 70), (200, 200, 200), 1)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    markers = ((0, 4, 4), (1, width - 54, 4), (2, width - 54, height - 54), (3, 4, height - 54))
    for mid, mx, my in markers:
        m_img = cv2.cvtColor(cv2.aruco.generateImageMarker(aruco_dict, mid, 50), cv2.COLOR_GRAY2BGR)
        card[my:my+50, mx:mx+50] = m_img

    cv2.imwrite(filename, card)
    return filename
