# WRO Car

Python-код для Raspberry Pi 5 и OAK-1 под WRO Future Engineers.

## Структура

- `wro_car/config.py` - константы и настройки.
- `wro_car/models.py` - структуры данных детекций и команд.
- `wro_car/utils.py` - общие утилиты и оценка расстояния.
- `wro_car/pid.py` - ПИД-регулятор.
- `wro_car/camera.py` - захват с OAK-1, HSV-настройки, поиск объектов.
- `wro_car/drive_logic.py` - логика объезда и расчёт команд движения.
- `wro_car/serial_comm.py` - неблокирующая связь с Arduino.
- `wro_car/ui.py` - отрисовка отладочной информации.
- `wro_car/app.py` - основной цикл приложения.
- `oak_detect_telegram.py` - точка входа.

## Запуск

```bash
pip install -r requirements.txt
python3 oak_detect_telegram.py
```
