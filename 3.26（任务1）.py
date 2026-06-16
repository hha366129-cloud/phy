import cv2
import numpy as np
import imutils
from imutils import contours

# ==========================================
# 参数设置区
# ==========================================
# 信用卡类型字典 (根据第一位数字判断)
FIRST_NUMBER = {
    "3": "American Express",
    "4": "Visa",
    "5": "MasterCard",
    "6": "Discover Card"
}
# 你的信用卡图片路径 和 包含0-9的参考模板图片路径
args = {
    "image": "credit_card.png",  # 替换为你保存的图片名
    "reference": "reference.png"  # 你需要一张包含0-9的OCR-A字体参考图
}
# 1. 处理模板图像 (最精简版)
# ==========================================
ref = cv2.imread(args["reference"])

if ref is None:
    print("警告: 未找到模板图片，请检查路径。")
else:
    # 灰度化 -> 二值化 (反色：背景变黑，数字变白)
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    ref = cv2.threshold(ref, 10, 255, cv2.THRESH_BINARY_INV)[1]

    # 寻找轮廓 (RETR_EXTERNAL 只寻找最外层轮廓，非常适合你这张干净的图)
    refCnts = cv2.findContours(ref.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    refCnts = imutils.grab_contours(refCnts)

    # 打印测试信息
    print(f"DEBUG: 从模板图中找到了 {len(refCnts)} 个轮廓。")

    # 从左到右排序
    refCnts = contours.sort_contours(refCnts, method="left-to-right")[0]

    # 制作模板字典
    digits = {}
    for (i, c) in enumerate(refCnts):
        (x, y, w, h) = cv2.boundingRect(c)
        roi = ref[y:y + h, x:x + w]
        roi = cv2.resize(roi, (57, 88))
        digits[i] = roi

# ==========================================
# 2. 处理信用卡图像 (定位数字区域)
# ==========================================
# 初始化几个形态学操作的卷积核
rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

# 读取信用卡图片，并调整宽度以便处理
image = cv2.imread(args["image"])
image = imutils.resize(image, width=300)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 执行顶帽操作 (Top-hat)：突出深色背景上的亮色区域 (我们的数字)
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rectKernel)

# 计算 Scharr 梯度 (边缘检测，只计算x方向)
gradX = cv2.Sobel(tophat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
gradX = np.absolute(gradX)
(minVal, maxVal) = (np.min(gradX), np.max(gradX))
gradX = (255 * ((gradX - minVal) / (maxVal - minVal)))
gradX = gradX.astype("uint8")

# 执行闭操作：将相邻的数字连接成一个块 (一组4个数字)
gradX = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, rectKernel)
# 二值化 (Otsu's thresholding)
thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
# 再次闭操作，填补小空洞
thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sqKernel)

# ==========================================
# 3. 提取轮廓并过滤出 4 个数字块
# ==========================================
cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)
locs = []  # 用于存储通过筛选的数字块位置

for (i, c) in enumerate(cnts):
    # 计算边界框并计算宽高比
    (x, y, w, h) = cv2.boundingRect(c)
    ar = w / float(h)

    # 根据信用卡的实际比例过滤轮廓 (寻找长方形的数字块)
    if ar > 2.5 and ar < 4.0:
        if (w > 40 and w < 55) and (h > 10 and h < 20):
            locs.append((x, y, w, h))

# 将数字块从左到右排序
locs = sorted(locs, key=lambda x: x[0])
output = []

# ==========================================
# 4. 遍历每个数字块，提取单字并进行模板匹配
# ==========================================
# 注意：以下代码需要确保前面成功提取了 digits 模板
if 'digits' in locals():
    for (i, (gX, gY, gW, gH)) in enumerate(locs):
        groupOutput = []
        # 提取每一组(4个数字)的区域，并向外扩展一点点
        group = gray[gY - 5:gY + gH + 5, gX - 5:gX + gW + 5]
        group = cv2.threshold(group, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

        # 找到这组数字中的每一个单独的数字轮廓
        charCnts = cv2.findContours(group.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        charCnts = imutils.grab_contours(charCnts)
        charCnts = contours.sort_contours(charCnts, method="left-to-right")[0]

        for c in charCnts:
            (x, y, w, h) = cv2.boundingRect(c)
            roi = group[y:y + h, x:x + w]
            roi = cv2.resize(roi, (57, 88))

            # 模板匹配：计算得分
            scores = []
            for (digit, digitROI) in digits.items():
                result = cv2.matchTemplate(roi, digitROI, cv2.TM_CCOEFF)
                (_, score, _, _) = cv2.minMaxLoc(result)
                scores.append(score)

            # 得分最高的即为识别出的数字
            groupOutput.append(str(np.argmax(scores)))

        # 在原图上画框并显示识别结果
        cv2.rectangle(image, (gX - 5, gY - 5), (gX + gW + 5, gY + gH + 5), (0, 0, 255), 2)
        cv2.putText(image, "".join(groupOutput), (gX, gY - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        output.extend(groupOutput)

    # 打印最终结果
    print("信用卡类型: {}".format(FIRST_NUMBER.get(output[0], "未知")))
    print("信用卡卡号: {}".format("".join(output)))

    # 显示结果图片
    cv2.imshow("Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()