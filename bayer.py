import numpy as np
from scipy import ndimage

def get_bayer_masks(n_rows, n_cols):
    masks = np.zeros((n_rows, n_cols, 3), dtype=bool)
    
    masks[0::2, 1::2, 0] = True  # Красные
    masks[0::2, 0::2, 1] = True  # Зелёные в четных строках
    masks[1::2, 1::2, 1] = True  # Зелёные в нечетных строках
    masks[1::2, 0::2, 2] = True  # Синие
    
    return masks

def get_colored_img(raw_img):
    n_rows, n_cols = raw_img.shape
    masks = get_bayer_masks(n_rows, n_cols)
    
    colored_img = np.zeros((n_rows, n_cols, 3), dtype=np.uint8)
    colored_img[masks[:, :, 0], 0] = raw_img[masks[:, :, 0]]
    colored_img[masks[:, :, 1], 1] = raw_img[masks[:, :, 1]]
    colored_img[masks[:, :, 2], 2] = raw_img[masks[:, :, 2]]
    
    return colored_img

def get_raw_img(colored_img):
    n_rows, n_cols, _ = colored_img.shape
    masks = get_bayer_masks(n_rows, n_cols)
    
    raw_img = np.zeros((n_rows, n_cols), dtype=np.uint8)
    raw_img[masks[:, :, 0]] = colored_img[masks[:, :, 0], 0]
    raw_img[masks[:, :, 1]] = colored_img[masks[:, :, 1], 1]
    raw_img[masks[:, :, 2]] = colored_img[masks[:, :, 2], 2]
    
    return raw_img

def bilinear_interpolation(raw_img):
    """
    Оптимизированная билинейная интерполяция
    """
    n_rows, n_cols = raw_img.shape
    masks = get_bayer_masks(n_rows, n_cols)
    
    # Конвертируем в float для вычислений
    raw_float = raw_img.astype(np.float64)
    
    # Инициализируем результат
    result = np.zeros((n_rows, n_cols, 3), dtype=np.float64)
    
    # Устанавливаем известные значения
    for c in range(3):
        result[:, :, c][masks[:, :, c]] = raw_float[masks[:, :, c]]
    
    # Раздельные каналы
    R = result[:, :, 0]
    G = result[:, :, 1]
    B = result[:, :, 2]
    
    # Маски
    red_mask = masks[:, :, 0]
    green_mask = masks[:, :, 1]
    blue_mask = masks[:, :, 2]
    
    # 1. Интерполяция зеленого канала
    # Ядро для интерполяции зеленого
    kernel_green = np.array([[0, 1, 0],
                             [1, 0, 1],
                             [0, 1, 0]], dtype=np.float64) / 4.0
    
    G_interp = ndimage.convolve(G, kernel_green, mode='mirror')
    G[~green_mask] = G_interp[~green_mask]
    
    # 2. Интерполяция красного и синего каналов
    # Векторизованная версия для красного на зеленых позициях
    # Красный на зеленых в четных строках (горизонтальные соседи)
    even_rows_mask = np.zeros((n_rows, n_cols), dtype=bool)
    even_rows_mask[0::2, :] = True
    
    green_even_mask = green_mask & even_rows_mask
    if np.any(green_even_mask):
        # Используем срезы для векторной операции
        for j in range(n_cols):
            if j > 0 and j < n_cols - 1:
                cols = green_even_mask[:, j]
                if np.any(cols):
                    R[cols, j] = (R[cols, j-1] + R[cols, j+1]) / 2.0
    
    # Красный на зеленых в нечетных строках (вертикальные соседи)
    odd_rows_mask = ~even_rows_mask
    green_odd_mask = green_mask & odd_rows_mask
    if np.any(green_odd_mask):
        for i in range(n_rows):
            if i > 0 and i < n_rows - 1:
                rows = green_odd_mask[i, :]
                if np.any(rows):
                    R[i, rows] = (R[i-1, rows] + R[i+1, rows]) / 2.0
    
    # Синий на зеленых в четных строках (вертикальные соседи)
    if np.any(green_even_mask):
        for i in range(n_rows):
            if i > 0 and i < n_rows - 1:
                rows = green_even_mask[i, :]
                if np.any(rows):
                    B[i, rows] = (B[i-1, rows] + B[i+1, rows]) / 2.0
    
    # Синий на зеленых в нечетных строках (горизонтальные соседи)
    if np.any(green_odd_mask):
        for j in range(n_cols):
            if j > 0 and j < n_cols - 1:
                cols = green_odd_mask[:, j]
                if np.any(cols):
                    B[cols, j] = (B[cols, j-1] + B[cols, j+1]) / 2.0
    
    # 3. Красный на синих позициях и синий на красных позициях
    # Диагональное ядро
    kernel_diag = np.array([[0.25, 0, 0.25],
                            [0, 0, 0],
                            [0.25, 0, 0.25]], dtype=np.float64)
    
    R_diag = ndimage.convolve(R, kernel_diag, mode='mirror')
    B_diag = ndimage.convolve(B, kernel_diag, mode='mirror')
    
    R[blue_mask] = R_diag[blue_mask]
    B[red_mask] = B_diag[red_mask]
    
    # Собираем результат
    result[:, :, 0] = R
    result[:, :, 1] = G
    result[:, :, 2] = B
    
    # Обрезаем и конвертируем
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result

def improved_interpolation(raw_img):
    """
    Улучшенная интерполяция по Malvar et al. (2004)
    """
    n_rows, n_cols = raw_img.shape
    
    # Конвертируем в float64
    raw_float = raw_img.astype(np.float64)
    
    # Получаем маски
    masks = get_bayer_masks(n_rows, n_cols)
    red_mask = masks[:, :, 0]
    green_mask = masks[:, :, 1]
    blue_mask = masks[:, :, 2]
    
    # Инициализируем каналы
    R = np.zeros((n_rows, n_cols), dtype=np.float64)
    G = np.zeros((n_rows, n_cols), dtype=np.float64)
    B = np.zeros((n_rows, n_cols), dtype=np.float64)
    
    # Заполняем известные значения
    R[red_mask] = raw_float[red_mask]
    G[green_mask] = raw_float[green_mask]
    B[blue_mask] = raw_float[blue_mask]
    
    # 1. Интерполяция зеленого канала на красных и синих позициях
    kernel_G_RB = np.array([
        [ 0,  0, -1,  0,  0],
        [ 0,  0,  2,  0,  0],
        [-1,  2,  4,  2, -1],
        [ 0,  0,  2,  0,  0],
        [ 0,  0, -1,  0,  0]
    ], dtype=np.float64) / 8.0
    
    G_interp = ndimage.convolve(raw_float, kernel_G_RB, mode='mirror')
    G[red_mask | blue_mask] = G_interp[red_mask | blue_mask]
    
    # 2. Интерполяция красного и синего на зеленых позициях
    kernel_R_Geven_B_Godd = np.array([
        [ 0,  0,  0.5,  0,  0],
        [ 0, -1,    0, -1,  0],
        [-1,  4,    5,  4, -1],
        [ 0, -1,    0, -1,  0],
        [ 0,  0,  0.5,  0,  0]
    ], dtype=np.float64) / 8.0
    
    kernel_R_Godd_B_Geven = np.array([
        [ 0,  0,   -1,  0,  0],
        [ 0, -1,    4, -1,  0],
        [ 0.5,  0,    5,  0,  0.5],
        [ 0, -1,    4, -1,  0],
        [ 0,  0,   -1,  0,  0]
    ], dtype=np.float64) / 8.0
    
    # Применяем фильтры
    R_Geven = ndimage.convolve(raw_float, kernel_R_Geven_B_Godd, mode='mirror')
    R_Godd = ndimage.convolve(raw_float, kernel_R_Godd_B_Geven, mode='mirror')
    B_Geven = ndimage.convolve(raw_float, kernel_R_Godd_B_Geven, mode='mirror')
    B_Godd = ndimage.convolve(raw_float, kernel_R_Geven_B_Godd, mode='mirror')
    
    # Определяем маски зеленых пикселей разных типов
    even_rows = np.zeros((n_rows, n_cols), dtype=bool)
    even_rows[0::2, :] = True
    even_cols = np.zeros((n_rows, n_cols), dtype=bool)
    even_cols[:, 0::2] = True
    green_even = green_mask & even_rows & even_cols
    
    odd_rows = np.zeros((n_rows, n_cols), dtype=bool)
    odd_rows[1::2, :] = True
    odd_cols = np.zeros((n_rows, n_cols), dtype=bool)
    odd_cols[:, 1::2] = True
    green_odd = green_mask & odd_rows & odd_cols
    
    # Заполняем R и B на зеленых позициях
    R[green_even] = R_Geven[green_even]
    R[green_odd] = R_Godd[green_odd]
    B[green_even] = B_Geven[green_even]
    B[green_odd] = B_Godd[green_odd]
    
    # 3. Интерполяция красного на синих позициях и синего на красных
    kernel_R_B_B_R = np.array([
        [ 0,   0, -1.5,   0,   0],
        [ 0,   2,    0,   2,   0],
        [-1.5, 0,    6,   0, -1.5],
        [ 0,   2,    0,   2,   0],
        [ 0,   0, -1.5,   0,   0]
    ], dtype=np.float64) / 8.0
    
    R_B = ndimage.convolve(raw_float, kernel_R_B_B_R, mode='mirror')
    B_R = ndimage.convolve(raw_float, kernel_R_B_B_R, mode='mirror')
    
    R[blue_mask] = R_B[blue_mask]
    B[red_mask] = B_R[red_mask]
    
    # 4. Сборка результата
    result = np.zeros((n_rows, n_cols, 3), dtype=np.float64)
    result[:, :, 0] = np.clip(np.round(R), 0, 255)
    result[:, :, 1] = np.clip(np.round(G), 0, 255)
    result[:, :, 2] = np.clip(np.round(B), 0, 255)
    
    return result.astype(np.uint8)

def compute_psnr(img_pred, img_gt):
    if img_pred.shape != img_gt.shape:
        raise ValueError("Images must have the same dimensions")
    
    img_pred_f = img_pred.astype(np.float64)
    img_gt_f = img_gt.astype(np.float64)
    
    # Вычисляем MSE
    diff = img_pred_f - img_gt_f
    mse = np.mean(diff ** 2)
    
    if mse == 0:
        raise ValueError("MSE is zero")
    
    # Берем максимальное значение пикселя из эталонного изображения
    max_pixel = np.max(img_gt_f)
    
    psnr = 10.0 * np.log10(max_pixel * max_pixel / mse)
    
    return psnr
if __name__ == "__main__":
    from PIL import Image

    raw_img_path = "tests/04_unittest_bilinear_img_input/02.png"
    raw_img = np.array(Image.open(raw_img_path))

    img_bilinear = bilinear_interpolation(raw_img)
    Image.fromarray(img_bilinear).save("bilinear.png")

    img_improved = improved_interpolation(raw_img)
    Image.fromarray(img_improved).save("improved.png")