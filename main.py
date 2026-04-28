import cv2 as cv
import numpy as np
import os


def load_images():
    img1 = cv.imread("images/img1.jpg")
    img2 = cv.imread("images/img2.jpg")
    img3 = cv.imread("images/img3.jpg")

    if img1 is None or img2 is None or img3 is None:
        print("Image loading failed")
        return None

    scale = 0.6
    img1 = cv.resize(img1, None, fx=scale, fy=scale)
    img2 = cv.resize(img2, None, fx=scale, fy=scale)
    img3 = cv.resize(img3, None, fx=scale, fy=scale)

    return img1, img2, img3


def find_homography(src_img, dst_img):
    sift = cv.SIFT_create(4000)

    gray_src = cv.cvtColor(src_img, cv.COLOR_BGR2GRAY)
    gray_dst = cv.cvtColor(dst_img, cv.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray_src, None)
    kp2, des2 = sift.detectAndCompute(gray_dst, None)

    if des1 is None or des2 is None:
        print("Descriptor not found")
        return None

    matcher = cv.BFMatcher(cv.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)

    good = []

    for m, n in matches:
        if m.distance < 0.68 * n.distance:
            good.append(m)

    print("Good matches:", len(good))

    if len(good) < 10:
        return None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

    H, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 3.0)

    return H


def paste_image(canvas, img, x, y):
    h, w = img.shape[:2]

    part = canvas[y:y+h, x:x+w]

    mask = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    mask = mask > 0

    part[mask] = img[mask]

    canvas[y:y+h, x:x+w] = part


def blend_images(base, new_img):
    gray_new = cv.cvtColor(new_img, cv.COLOR_BGR2GRAY)
    new_mask = gray_new > 0

    gray_base = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    base_mask = gray_base > 0

    overlap_mask = new_mask & base_mask
    only_new_mask = new_mask & (~base_mask)

    base[only_new_mask] = new_img[only_new_mask]

    base[overlap_mask] = (
        0.7 * base[overlap_mask] + 0.3 * new_img[overlap_mask]
    ).astype(np.uint8)

    return base


def crop_result(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    mask = gray > 5

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]

    if len(rows) == 0 or len(cols) == 0:
        return img

    y1, y2 = rows[0], rows[-1]
    x1, x2 = cols[0], cols[-1]

    cropped = img[y1:y2 + 1, x1:x2 + 1]

    # second crop: remove rows/columns that are mostly black
    gray2 = cv.cvtColor(cropped, cv.COLOR_BGR2GRAY)
    mask2 = gray2 > 5

    row_ratio = mask2.mean(axis=1)
    col_ratio = mask2.mean(axis=0)

    good_rows = np.where(row_ratio > 0.85)[0]
    good_cols = np.where(col_ratio > 0.75)[0]

    if len(good_rows) == 0 or len(good_cols) == 0:
        return cropped

    y1, y2 = good_rows[0], good_rows[-1]
    x1, x2 = good_cols[0], good_cols[-1]

    final_crop = cropped[y1:y2 + 1, x1:x2 + 1]

    return final_crop


def main():
    images = load_images()

    if images is None:
        return

    img1, img2, img3 = images

    h, w = img2.shape[:2]

    canvas_width = w * 3
    canvas_height = h * 2

    move_x = w
    move_y = h // 2

    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    # Put center image first
    paste_image(canvas, img2, move_x, move_y)

    T = np.array([
        [1, 0, move_x],
        [0, 1, move_y],
        [0, 0, 1]
    ])

    # img1 -> img2
    H1 = find_homography(img1, img2)

    if H1 is not None:
        warped1 = cv.warpPerspective(img1, T @ H1, (canvas_width, canvas_height))
        canvas = blend_images(canvas, warped1)
    else:
        print("img1 stitching failed")

    # img3 -> img2
    H3 = find_homography(img3, img2)

    if H3 is not None:
        warped3 = cv.warpPerspective(img3, T @ H3, (canvas_width, canvas_height))
        canvas = blend_images(canvas, warped3)
    else:
        print("img3 stitching failed")

    # Put center image again to make the middle clean
    paste_image(canvas, img2, move_x, move_y)

    result = crop_result(canvas)

    if not os.path.exists("results"):
        os.makedirs("results")

    cv.imwrite("results/panorama_result.jpg", result)

    cv.imshow("Panorama Result", result)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()