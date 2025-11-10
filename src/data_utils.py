import pandas as pd
import re

print('data_utils_imported')

def clean_text(text):
    """
    Очистка текста: нижний регистр, удаление ссылок, упоминаний, эмодзи, лишних пробелов
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # ссылки
    text = re.sub(r"@\w+", "", text)            # упоминания
    text = re.sub(r"[^а-яёa-z0-9\s]", "", text) # спецсимволы
    text = re.sub(r"\s+", " ", text).strip()    # лишние пробелы
    return text

def preprocess_dataset(input_csv, output_csv):
    raw_data = pd.read_csv(input_csv, sep='\t', on_bad_lines='skip', header=None, names=['texts'])
    texts_series = raw_data['texts']
    texts_series = texts_series.str.replace(r'[:;=8][\-~*]?[)(DPp/\\|oO]', '', regex=True).str.strip()
    texts_series = texts_series.str.lower() # приводим к нижнему регистру
    texts_series = texts_series.str.replace(r'@\w+', '', regex=True) # удаляем упоминания пользователей
    texts_series = texts_series.str.replace(r'http\S+', '', regex=True) # удаляем ссылки
    texts_series = texts_series.str.replace('\t', '.', regex=True) # Заменяем символ переноса на точку
    texts_series = texts_series.str.strip() # удаляем лишние пробелы в начале и конце
    texts_series = texts_series.str.replace(r'\s+', ' ', regex=True) # заменяем множественные пробелы одним
    texts_series = texts_series.drop(texts_series[texts_series==''].index) # Удаляем пустые строки
    texts_series = texts_series.dropna() # удаляем пустые строки
    
    texts_series.to_csv(output_csv, index=False, header=False, sep='\t')

    print('preprocess_dataset executed sucessful')
