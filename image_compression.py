import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
import os

# ==================== PCA СЖАТИЕ ====================

def pca_compression(matrix, p):
    """
    Сжатие изображения с помощью PCA
    """
    # 1. Центрирование каждой строки матрицы
    mean = np.mean(matrix, axis=1, keepdims=True)
    M_centered = matrix - mean
    
    # 2. Матрица ковариации
    C = np.cov(M_centered)
    
    # 3. Собственные значения и векторы
    eig_val, eig_vec = np.linalg.eigh(C)
    
    # 4-6. Сортировка по убыванию собственных значений
    idx = np.argsort(eig_val)[::-1]
    eig_val_sorted = eig_val[idx]
    eig_vec_sorted = eig_vec[:, idx]
    
    # 7. Оставляем только p первых собственных векторов
    eig_vec_p = eig_vec_sorted[:, :p]
    
    # 8. Проекция данных на новое пространство
    projection = eig_vec_p.T @ M_centered
    
    # Возвращаем mean как 1D массив (flatten)
    return (eig_vec_p, projection, mean.flatten())

def pca_decompression(compressed):
    """
    Восстановление изображения с помощью PCA
    """
    # Если compressed - это список (многоканальное изображение)
    if isinstance(compressed, list) and len(compressed) > 0:
        reconstructed_channels = []
        
        for channel_data in compressed:
            if isinstance(channel_data, tuple) and len(channel_data) == 3:
                eigenvectors, projection, mean = channel_data
                
                # Преобразуем mean из 1D обратно в 2D
                mean_2d = mean.reshape(-1, 1)
                
                # Восстановление канала
                reconstructed_channel = eigenvectors @ projection + mean_2d
                reconstructed_channels.append(reconstructed_channel)
        
        # Собираем многоканальное изображение
        # Все каналы должны иметь одинаковый размер
        min_height = min(ch.shape[0] for ch in reconstructed_channels)
        min_width = min(ch.shape[1] for ch in reconstructed_channels)
        
        # Обрезаем все каналы до одинакового размера
        trimmed_channels = []
        for channel in reconstructed_channels:
            trimmed = channel[:min_height, :min_width]
            trimmed_channels.append(trimmed)
        
        # Собираем и округляем
        result = np.stack(trimmed_channels, axis=-1)
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result
    
    # Если compressed - это tuple (один канал)
    elif isinstance(compressed, tuple) and len(compressed) == 3:
        eigenvectors, projection, mean = compressed
        
        # Преобразуем mean из 1D обратно в 2D
        mean_2d = mean.reshape(-1, 1)
        
        # Восстановление одного канала
        reconstructed = eigenvectors @ projection + mean_2d
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        return reconstructed
    
    else:
        raise ValueError("Неправильный формат compressed данных")

def pca_visualize():
    """
    Визуализация PCA с разным количеством компонент
    """
    # Загрузка изображения
    img = np.array(Image.open('test_image.png').convert('RGB'))
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    components_list = [5, 10, 20, 50, 100, 200]
    
    for i, p in enumerate(components_list):
        compressed_channels = []
        for channel in range(3):
            matrix = img[:, :, channel].astype(float)
            compressed = pca_compression(matrix, p)
            compressed_channels.append(compressed)
        
        # Восстановление
        reconstructed = pca_decompression(compressed_channels)
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        
        ax = axes[i // 3, i % 3]
        ax.imshow(reconstructed)
        ax.set_title(f'Components: {p}')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('pca_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

# ==================== JPEG СЖАТИЕ ====================

# Стандартные матрицы квантования
y_quantization_matrix = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

color_quantization_matrix = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
])

def rgb2ycbcr(image):
    """
    Преобразование RGB в YCbCr
    """
    R, G, B = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.1687 * R - 0.3313 * G + 0.5 * B + 128
    Cr = 0.5 * R - 0.4187 * G - 0.0813 * B + 128
    
    return np.stack([Y, Cb, Cr], axis=2)

def ycbcr2rgb(image):
    """
    Преобразование YCbCr в RGB
    """
    Y, Cb, Cr = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    
    R = Y + 1.402 * (Cr - 128)
    G = Y - 0.34414 * (Cb - 128) - 0.71414 * (Cr - 128)
    B = Y + 1.772 * (Cb - 128)
    
    rgb = np.stack([R, G, B], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)

def get_gauss_1():
    """
    Размытие цветовых компонент Cb и Cr
    """
    img = np.array(Image.open('test_image.png').convert('RGB'))
    ycbcr = rgb2ycbcr(img.astype(float))
    
    # Размываем Cb и Cr
    ycbcr[:, :, 1] = gaussian_filter(ycbcr[:, :, 1], sigma=10)
    ycbcr[:, :, 2] = gaussian_filter(ycbcr[:, :, 2], sigma=10)
    
    result = ycbcr2rgb(ycbcr)
    Image.fromarray(result).save('gauss_1.png')

def get_gauss_2():
    """
    Размытие компоненты яркости Y
    """
    img = np.array(Image.open('test_image.png').convert('RGB'))
    ycbcr = rgb2ycbcr(img.astype(float))
    
    # Размываем Y
    ycbcr[:, :, 0] = gaussian_filter(ycbcr[:, :, 0], sigma=10)
    
    result = ycbcr2rgb(ycbcr)
    Image.fromarray(result).save('gauss_2.png')

def downsampling(component):
    """
    Уменьшение цветовых компонент в 2 раза
    """
    # Размытие гауссовым фильтром
    blurred = gaussian_filter(component, sigma=10)
    # Убираем каждую вторую строку и столбец
    downsampled = blurred[::2, ::2]
    return downsampled

def dct(block):
    """
    Дискретное косинусное преобразование
    """
    M, N = block.shape
    dct_block = np.zeros((M, N))
    
    for u in range(M):
        for v in range(N):
            alpha_u = 1/np.sqrt(2) if u == 0 else 1
            alpha_v = 1/np.sqrt(2) if v == 0 else 1
            
            sum_val = 0
            for x in range(M):
                for y in range(N):
                    cos1 = np.cos((2*x + 1) * u * np.pi / (2*M))
                    cos2 = np.cos((2*y + 1) * v * np.pi / (2*N))
                    sum_val += block[x, y] * cos1 * cos2
            
            dct_block[u, v] = (alpha_u * alpha_v * sum_val) / 4
    
    return dct_block

def quantization(block, quantization_matrix):
    """
    Квантование блока
    """
    quantized = np.round(block / quantization_matrix)
    return quantized

def own_quantization_matrix(default_quantization_matrix, q):
    """
    Генерация матрицы квантования по Quality Factor
    """
    if q == 100:
        S = 1
    elif 50 <= q <= 99:
        S = 200 - 2 * q
    else:  # 1 <= q < 50
        S = 5000 / q
    
    new_matrix = np.floor((50 + S * default_quantization_matrix) / 100)
    # Заменяем нули на единицы
    new_matrix[new_matrix == 0] = 1
    return new_matrix

def zigzag(block):
    """
    Зигзаг-сканирование блока
    """
    rows, cols = block.shape
    result = []
    
    for i in range(rows + cols - 1):
        if i % 2 == 0:  # Движение вверх
            row = min(i, rows - 1)
            col = i - row
            while row >= 0 and col < cols:
                result.append(block[row, col])
                row -= 1
                col += 1
        else:  # Движение вниз
            col = min(i, cols - 1)
            row = i - col
            while col >= 0 and row < rows:
                result.append(block[row, col])
                row += 1
                col -= 1
    
    return result

def compression(zigzag_list):
    """
    Сжатие последовательности после зигзаг-сканирования
    """
    compressed = []
    zero_count = 0
    
    for value in zigzag_list:
        if value == 0:
            zero_count += 1
        else:
            if zero_count > 0:
                compressed.extend([0, zero_count])
                zero_count = 0
            compressed.append(value)
    
    # Добавляем оставшиеся нули в конце
    if zero_count > 0:
        compressed.extend([0, zero_count])
    
    return compressed

def inverse_compression(compressed_list):
    """
    Обратное сжатие
    """
    decompressed = []
    i = 0
    
    while i < len(compressed_list):
        if compressed_list[i] == 0 and i + 1 < len(compressed_list):
            # Нашли пару (0, количество_нулей)
            zero_count = compressed_list[i + 1]
            decompressed.extend([0] * zero_count)
            i += 2
        else:
            decompressed.append(compressed_list[i])
            i += 1
    
    return decompressed

def inverse_zigzag(input_list):
    """
    Обратное зигзаг-сканирование
    """
    block = np.zeros((8, 8))
    rows, cols = 8, 8
    idx = 0
    
    for i in range(rows + cols - 1):
        if i % 2 == 0:  # Движение вверх
            row = min(i, rows - 1)
            col = i - row
            while row >= 0 and col < cols and idx < len(input_list):
                block[row, col] = input_list[idx]
                idx += 1
                row -= 1
                col += 1
        else:  # Движение вниз
            col = min(i, cols - 1)
            row = i - col
            while col >= 0 and row < rows and idx < len(input_list):
                block[row, col] = input_list[idx]
                idx += 1
                row += 1
                col -= 1
    
    return block

def inverse_quantization(block, quantization_matrix):
    """
    Обратное квантование
    """
    return block * quantization_matrix

def inverse_dct(block):
    """
    Обратное дискретное косинусное преобразование
    """
    M, N = block.shape
    idct_block = np.zeros((M, N))
    
    for x in range(M):
        for y in range(N):
            sum_val = 0
            for u in range(M):
                for v in range(N):
                    alpha_u = 1/np.sqrt(2) if u == 0 else 1
                    alpha_v = 1/np.sqrt(2) if v == 0 else 1
                    
                    cos1 = np.cos((2*x + 1) * u * np.pi / (2*M))
                    cos2 = np.cos((2*y + 1) * v * np.pi / (2*N))
                    sum_val += alpha_u * alpha_v * block[u, v] * cos1 * cos2
            
            idct_block[x, y] = sum_val / 4
    
    return np.round(idct_block)

def upsampling(component):
    """
    Увеличение цветовых компонент в 2 раза
    """
    h, w = component.shape
    upsampled = np.zeros((h * 2, w * 2))
    
    for i in range(h):
        for j in range(w):
            upsampled[2*i, 2*j] = component[i, j]
            upsampled[2*i, 2*j + 1] = component[i, j]
            upsampled[2*i + 1, 2*j] = component[i, j]
            upsampled[2*i + 1, 2*j + 1] = component[i, j]
    
    return upsampled

def jpeg_compression(img, quantization_matrixes):
    """
    Полное сжатие изображения алгоритмом JPEG
    """
    # 1. Переводим в YCbCr
    ycbcr = rgb2ycbcr(img.astype(float))
    h, w = ycbcr.shape[:2]
    
    # 2. Уменьшаем цветовые компоненты
    Cb_down = downsampling(ycbcr[:, :, 1])
    Cr_down = downsampling(ycbcr[:, :, 2])
    Y = ycbcr[:, :, 0]
    
    # Подготовка для блоков
    compressed_data = [[], [], []]  # Y, Cb, Cr
    
    # Обрабатываем каждый канал
    channels = [Y, Cb_down, Cr_down]
    
    for channel_idx, channel in enumerate(channels):
        ch_h, ch_w = channel.shape
        # Дополняем до кратного 8
        padded_h = ((ch_h + 7) // 8) * 8
        padded_w = ((ch_w + 7) // 8) * 8
        channel_padded = np.zeros((padded_h, padded_w))
        channel_padded[:ch_h, :ch_w] = channel
        
        # Обрабатываем блоки 8x8
        for i in range(0, padded_h, 8):
            for j in range(0, padded_w, 8):
                block = channel_padded[i:i+8, j:j+8]
                
                # 3. Переводим в диапазон [-128, 127]
                block_centered = block - 128
                
                # 4. Применяем ДКП, квантование, зигзаг и сжатие
                dct_block = dct(block_centered)
                
                # Выбираем матрицу квантования
                quant_matrix = quantization_matrixes[0] if channel_idx == 0 else quantization_matrixes[1]
                quantized = quantization(dct_block, quant_matrix)
                
                zigzag_list = zigzag(quantized)
                compressed_block = compression(zigzag_list)
                
                compressed_data[channel_idx].append(compressed_block)
    
    return compressed_data

def jpeg_decompression(result, result_shape, quantization_matrixes):
    """
    Декодирование изображения алгоритмом JPEG
    """
    h, w = result_shape[:2]
    channels_data = [[], [], []]  # Y, Cb, Cr
    
    # Восстанавливаем каждый канал
    for channel_idx in range(3):
        compressed_blocks = result[channel_idx]
        channel_blocks = []
        
        for compressed_block in compressed_blocks:
            # Обратное сжатие и зигзаг
            decompressed_list = inverse_compression(compressed_block)
            block_quantized = inverse_zigzag(decompressed_list)
            
            # Обратное квантование
            quant_matrix = quantization_matrixes[0] if channel_idx == 0 else quantization_matrixes[1]
            block_dct = inverse_quantization(block_quantized, quant_matrix)
            
            # Обратное ДКП
            block_centered = inverse_dct(block_dct)
            
            # Возвращаем в диапазон [0, 255]
            block = block_centered + 128
            channel_blocks.append(block)
        
        # Собираем блоки в целый канал
        if channel_idx == 0:  # Y компонента
            blocks_h = (h + 7) // 8
            blocks_w = (w + 7) // 8
            channel = np.zeros((blocks_h * 8, blocks_w * 8))
        else:  # Cb, Cr компоненты
            blocks_h = ((h // 2) + 7) // 8
            blocks_w = ((w // 2) + 7) // 8
            channel = np.zeros((blocks_h * 8, blocks_w * 8))
        
        block_idx = 0
        for i in range(0, channel.shape[0], 8):
            for j in range(0, channel.shape[1], 8):
                if block_idx < len(channel_blocks):
                    channel[i:i+8, j:j+8] = channel_blocks[block_idx]
                    block_idx += 1
        
        # Обрезаем до нужного размера
        if channel_idx == 0:
            channel = channel[:h, :w]
        else:
            channel = channel[:h//2, :w//2]
        
        channels_data[channel_idx] = channel
    
    # Увеличиваем цветовые компоненты
    Cb_upsampled = upsampling(channels_data[1])
    Cr_upsampled = upsampling(channels_data[2])
    
    # Обрезаем до исходного размера
    Cb_upsampled = Cb_upsampled[:h, :w]
    Cr_upsampled = Cr_upsampled[:h, :w]
    
    # Собираем YCbCr изображение
    ycbcr_reconstructed = np.stack([channels_data[0], Cb_upsampled, Cr_upsampled], axis=2)
    
    # Переводим в RGB
    rgb_reconstructed = ycbcr2rgb(ycbcr_reconstructed)
    
    return rgb_reconstructed

def jpeg_visualize():
    """
    Визуализация JPEG с разным Quality Factor
    """
    img = np.array(Image.open('test_image.png').convert('RGB'))
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    q_list = [1, 10, 25, 50, 75, 100]
    
    for i, q in enumerate(q_list):
        # Создаем матрицы квантования для данного Q
        y_quant = own_quantization_matrix(y_quantization_matrix, q)
        color_quant = own_quantization_matrix(color_quantization_matrix, q)
        quant_matrixes = [y_quant, color_quant]
        
        # Сжимаем и восстанавливаем
        compressed = jpeg_compression(img, quant_matrixes)
        reconstructed = jpeg_decompression(compressed, img.shape, quant_matrixes)
        
        ax = axes[i // 3, i % 3]
        ax.imshow(reconstructed)
        ax.set_title(f'Q = {q}')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('jpeg_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

# ==================== ОСНОВНОЙ КОД ====================

if __name__ == "__main__":
    # Создаем тестовое изображение если его нет
    if not os.path.exists('test_image.png'):
        # Создаем простое тестовое изображение
        test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(test_img).save('test_image.png')
    
    # Визуализация PCA
    print("Running PCA visualization...")
    pca_visualize()
    
    # Визуализация Gaussian фильтров
    print("Running Gaussian visualizations...")
    get_gauss_1()
    get_gauss_2()
    
    # Визуализация JPEG
    print("Running JPEG visualization...")
    jpeg_visualize()
    
    print("All visualizations completed!")