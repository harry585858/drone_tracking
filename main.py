import cv2
import numpy as np
import os

img_size = 256
target_box = 200
videopath = '' #add path!
output_dir = 'processed_frames'
allowed_error = 10
error_step = 2
def make_square(): #resize
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # capture!
    cap = cv2.VideoCapture(videopath)
    
    if not cap.isOpened():
        print(f"Error: '{videopath}' cannot open")
        return

    cnt = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # shape
        h, w = frame.shape[:2]

        cy, cx = h // 2, w // 2
        
        # start and end
        half_size = img_size // 2
        y1, y2 = max(0, cy - half_size), min(h, cy + half_size)
        x1, x2 = max(0, cx - half_size), min(w, cx + half_size)

        # make sqare
        square_img = frame[y1:y2, x1:x2]
        cv2.rectangle(square_img, (img_size//2-(target_box//2),img_size//2-(target_box//2)), (img_size//2+(target_box//2),img_size//2+(target_box//2)), (255,255,255), 2)
        # save
        save_path = os.path.join(output_dir, f"frame_{cnt:04d}.jpg")
        cv2.imwrite(save_path, square_img)

        # print
        cv2.imshow('Processing...', square_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        cnt += 1
        if cnt % 10 == 0:
            print(f"{cnt} please wait")

    cap.release()
    cv2.destroyAllWindows()
    print(f"{cnt}frame '{output_dir}'saved!")
def run():
    cnt = 1
    while True:
        prev_name = f'{output_dir}/frame_{cnt-1:04d}.jpg'
        curr_name = f'{output_dir}/frame_{cnt:04d}.jpg'
        
        if not os.path.exists(curr_name):
            break
            
        old_img = cv2.imread(prev_name)
        img = cv2.imread(curr_name)
        
        # greyscale
        old_gray = cv2.cvtColor(old_img, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        best_score = float('inf')
        best_idx = (0, 0)
        margin = allowed_error

        # find best idx
        for error_i in range(-allowed_error, allowed_error + 1, error_step):
            for error_j in range(-allowed_error, allowed_error + 1, error_step):
                # compare
                compare_old = old_gray[margin:-margin, margin:-margin]
                compare_curr = curr_gray[margin + error_i : img.shape[0] - margin + error_i, 
                                        margin + error_j : img.shape[1] - margin + error_j]
                
                diff = np.mean((compare_old.astype(float) - compare_curr.astype(float)) ** 2)
                
                if diff < best_score:
                    best_score = diff
                    best_idx = (error_i, error_j)

        # get diff
        dy, dx = best_idx
        aligned_curr = curr_gray[margin + dy : img.shape[0] - margin + dy, 
                                 margin + dx : img.shape[1] - margin + dx]
        aligned_old = old_gray[margin:-margin, margin:-margin]
        
        # abs diff
        diff_map = cv2.absdiff(aligned_old, aligned_curr)
        
        # mark white
        _, thresh = cv2.threshold(diff_map, 30, 255, cv2.THRESH_BINARY)
        
        # remove noise
        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # box
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        display_img = img[margin:-margin, margin:-margin].copy()
        
        for contour in contours:
            if cv2.contourArea(contour) > 50: # no noise
                x, y, w, h = cv2.boundingRect(contour)
                # draw box
                cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(display_img, "Target", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        cv2.imshow('Detection', display_img)
        cv2.imshow('Diff Mask', thresh) # for test
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
        cnt += 1

    cv2.destroyAllWindows()

if __name__ == '__main__':
    todo = int(input('1: make square box, 2: run, 3: exit \n입력: '))
    
    if todo == 1:
        make_square()
    elif todo == 2:
        run()
    elif todo == 3:
        print("END")
