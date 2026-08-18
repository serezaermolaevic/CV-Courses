import numpy as np

def extract_channel_plates(raw_img, crop=False):
    # 1. Получаем размеры изображения
    h, w = raw_img.shape[:2]
    plate_h = h // 3
    
    # 2. Инициализируем исходные координаты фрагментов как np.ndarray с типом int64
    coords = [
        np.array([2 * plate_h, 0], dtype=np.int64),  # Для Красного (R)
        np.array([plate_h, 0], dtype=np.int64),      # Для Зеленого (G)
        np.array([0, 0], dtype=np.int64)             # Для Синего (B)
    ]
    
    # 3. Нарезаем каналы (в исходном фото они обычно идут B, G, R сверху вниз)
    b_chanell = raw_img[0:plate_h, :]
    g_chanell = raw_img[plate_h:2*plate_h, :]
    r_chanell = raw_img[2*plate_h:3*plate_h, :]
    
    # Собираем каналы в нужном порядке (R, G, B)
    channels = [r_chanell, g_chanell, b_chanell]
    
    # 4. Обрабатываем флаг crop
    if crop:
        pad_h = int(plate_h * 0.1)
        pad_w = int(w * 0.1)
        
        # Обрезаем каждый канал по краям
        channels = [ch[pad_h:-pad_h, pad_w:-pad_w] for ch in channels]
        
        # Обновляем координаты внутри массивов NumPy
        coords = [np.array([arr[0] + pad_h, arr[1] + pad_w], dtype=np.int64) for arr in coords]
        
    # Возвращаем кортеж из трех обрезанных каналов и кортеж из трех ndarray-координат
    return tuple(channels), tuple(coords)

def find_relative_shift_pyramid(img_a, img_b):
    """
    Находит вектор сдвига (dy, dx) такой, что img_a(y, x) ~ img_b(y + dy, x + dx).
    Возвращает np.array([dy, dx], dtype=np.int64)
    """
    # Быстрая проверка: если изображения одинаковы
    if img_a.shape == img_b.shape and np.array_equal(img_a, img_b):
        return np.array([0, 0], dtype=np.int64)

    img_a = img_a.astype(np.float64)
    img_b = img_b.astype(np.float64)

    # Порог, до которого уменьшаем изображение пирамидой (по большей стороне)
    MAX_DIM = 500
    # Диапазон поиска на самом маленьком (грубом) уровне пирамиды
    COARSE_RANGE = 15
    # Диапазон уточнения на каждом следующем (более детальном) уровне.
    # При уменьшении в 2 раза координата округляется максимум на 1 пиксель,
    # после апскейла (*2) ошибка становится максимум 2 пикселя, поэтому
    # диапазона 2 достаточно для гарантированного уточнения; берём 3 с запасом.
    FINE_RANGE = 1

    def build_pyramid(img):
        pyramid = [img]
        h, w = img.shape[:2]
        # строим уровни, пока размер не станет достаточно маленьким
        while max(h, w) > MAX_DIM and h >= 16 and w >= 16:
            img = img[::2, ::2]
            pyramid.append(img)
            h, w = img.shape[:2]
        return pyramid

    def search_shift(a, b, dy0, dx0, search_range):
        """Ищет лучший сдвиг (по MSE) в окне search_range вокруг (dy0, dx0)."""
        h, w = a.shape[:2]
        best_mse = None
        best = (dy0, dx0)
        for dy in range(dy0 - search_range, dy0 + search_range + 1):
            for dx in range(dx0 - search_range, dx0 + search_range + 1):
                y_start = max(0, -dy)
                y_end = min(h, h - dy)
                x_start = max(0, -dx)
                x_end = min(w, w - dx)
                if y_start >= y_end or x_start >= x_end:
                    continue

                a_part = a[y_start:y_end, x_start:x_end]
                b_part = b[y_start + dy:y_end + dy, x_start + dx:x_end + dx]

                diff = a_part - b_part
                mse = np.mean(diff * diff)

                if best_mse is None or mse < best_mse:
                    best_mse = mse
                    best = (dy, dx)
        return best

    pyramid_a = build_pyramid(img_a)
    pyramid_b = build_pyramid(img_b)

    top_level = len(pyramid_a) - 1
    shift = (0, 0)

    # Идём от самого маленького (грубого) уровня к исходному размеру
    for level in range(top_level, -1, -1):
        curr_a = pyramid_a[level]
        curr_b = pyramid_b[level]

        if level == top_level:
            dy0, dx0 = 0, 0
            search_range = COARSE_RANGE
        else:
            dy0, dx0 = shift[0] * 2, shift[1] * 2
            search_range = FINE_RANGE

        shift = search_shift(curr_a, curr_b, dy0, dx0, search_range)

    return np.array([shift[0], shift[1]], dtype=np.int64)
def find_absolute_shifts(
    crops,
    crop_coords,
    find_relative_shift_fn,
):
    # 1. Распаковываем каналы и координаты в правильном порядке (R, G, B)
    r_chan, g_chan, b_chan = crops
    r_coord, g_coord, b_coord = crop_coords
    
    # 2. Вызываем функцию строго так, чтобы ЗЕЛЕНЫЙ канал шел ПЕРВЫМ аргументом
    g_to_r = find_relative_shift_fn(g_chan, r_chan)
    g_to_b = find_relative_shift_fn(g_chan, b_chan)
    
    # 3. Переводим относительные сдвиги в абсолютные.
    # Так как мы искали сдвиг ОТ зеленого К красному/синему, формула выглядит так:
    r_absolute = (g_coord - r_coord) - g_to_r
    b_absolute = (g_coord - b_coord) - g_to_b
    
    # 4. Возвращаем кортеж из трех абсолютных сдвигов
    return r_absolute ,b_absolute

def create_aligned_image(
    channels,
    channel_coords,
    r_absolute,
    b_absolute,
):
    # 1. Распаковываем три канала
    img_r, img_g, img_b = channels
    
    h_r, w_r = img_r.shape[:2]
    h_g, w_g = img_g.shape[:2]
    h_b, w_b = img_b.shape[:2]

    # 2. Используем channel_coords для определения позиций
    # channel_coords содержит [r_coord, g_coord, b_coord]
    r_coord, g_coord, b_coord = channel_coords
    
    # Позиции каналов в глобальной системе координат
    # r_absolute и b_absolute - это корректировки к координатам
    dy_r, dx_r = r_coord[0] + r_absolute[0], r_coord[1] + r_absolute[1]
    dy_g, dx_g = g_coord[0], g_coord[1]  # зеленый - опорный
    dy_b, dx_b = b_coord[0] + b_absolute[0], b_coord[1] + b_absolute[1]

    # 3. Находим границы общей области пересечения
    global_top = max(dy_r, dy_g, dy_b)
    global_bottom = min(dy_r + h_r, dy_g + h_g, dy_b + h_b)
    global_left = max(dx_r, dx_g, dx_b)
    global_right = min(dx_r + w_r, dx_g + w_g, dx_b + w_b)

    # 4. Проверяем пересечение
    if global_top >= global_bottom or global_left >= global_right:
        return np.zeros((h_g, w_g, 3), dtype=img_g.dtype)

    # 5. Вырезаем область
    cropped_r = img_r[global_top - dy_r : global_bottom - dy_r, 
                      global_left - dx_r : global_right - dx_r]
    cropped_g = img_g[global_top - dy_g : global_bottom - dy_g, 
                      global_left - dx_g : global_right - dx_g]
    cropped_b = img_b[global_top - dy_b : global_bottom - dy_b, 
                      global_left - dx_b : global_right - dx_b]

    return np.stack([cropped_r, cropped_g, cropped_b], axis=-1)

def find_relative_shift_fourier(img_a, img_b):
    """
    Находит вектор сдвига от img_a к img_b используя фазовую корреляцию.
    Возвращает np.array([dy, dx], dtype=np.int64)
    """
    # Быстрая проверка: если изображения одинаковы
    if img_a.shape == img_b.shape and np.array_equal(img_a, img_b):
        return np.array([0, 0], dtype=np.int64)
    
    # Преобразуем в float для вычислений
    img_a_float = img_a.astype(np.float64)
    img_b_float = img_b.astype(np.float64)
    
    # Вычитаем среднее для уменьшения эффектов освещения
    img_a_float = img_a_float - np.mean(img_a_float)
    img_b_float = img_b_float - np.mean(img_b_float)
    
    # Вычисляем FFT для обоих изображений
    fft_a = np.fft.fft2(img_a_float)
    fft_b = np.fft.fft2(img_b_float)
    
    # Вычисляем кросс-корреляцию через преобразование Фурье
    # F{C} = conj(F{I1}) * F{I2}
    cross_correlation_freq = np.conj(fft_a) * fft_b
    
    # Обратное преобразование Фурье для получения матрицы корреляции
    correlation = np.fft.ifft2(cross_correlation_freq)
    correlation = np.abs(correlation)
    
    # Находим пик корреляции
    h, w = correlation.shape
    max_idx = np.argmax(correlation)
    dy, dx = np.unravel_index(max_idx, (h, w))
    
    # Преобразуем координаты пика в сдвиг
    # Если пик находится во второй половине, это отрицательный сдвиг
    if dy > h // 2:
        dy = dy - h
    if dx > w // 2:
        dx = dx - w
    
    return np.array([dy, dx], dtype=np.int64)