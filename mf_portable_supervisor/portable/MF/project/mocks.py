# ============================================================================
# ЗАГЛУШКИ ДЛЯ ТЕСТИРОВАНИЯ (MOCKS)
# ============================================================================
# Эмуляция оборудования: MF (насосы) и Printer3DClient (принтер)
# Работает в Jupyter Notebook и обычных скриптах
# ============================================================================

import asyncio
import time


class MockSyringe:
    """Эмуляция шприца"""
    def __init__(self, volume_tick=0.1):
        self.parameters = type('Parameters', (), {'VolumeTick': volume_tick})()


class MockDevice:
    """Эмуляция устройства насосов"""
    def __init__(self, num_syringes=8):
        self.syringes = [MockSyringe(volume_tick=0.1) for _ in range(num_syringes)]
        self.active_syringes = [1, 1, 1, 1, 0, 0, 0, 0]  # Первые 4 активны


class MockMF:
    """
    ========================================================================
    ЗАГЛУШКА: MultiFluid Controller
    ========================================================================
    Эмулирует все методы реального MF клиента.
    """
    def __init__(self):
        self.device = MockDevice()
        self.positions = {i: 50000.0 for i in range(8)}  # Начальная позиция
        self.is_running = False
        self.valve_states = {i: 0 for i in range(8)}  # 0 = работа, 1 = заправка
        self._last_move_time = 0
        
    async def Stop(self, pumps=None):
        """Остановка насосов"""
        self.is_running = False
        pumps_str = f" {pumps}" if pumps else ""
        print(f"[MOCK MF] Stop(){pumps_str}")
        
    async def Start(self, pumps=None):
        """Запуск насосов"""
        self.is_running = True
        pumps_str = f" {pumps}" if pumps else ""
        print(f"[MOCK MF] Start(){pumps_str}")
        
    async def GetPositionsMF(self):
        """Получение текущих позиций (в тиках)"""
        # Эмуляция небольшого дрейфа позиций
        return self.positions.copy()
        
    async def SetSpeedAndVolumeToMove(self, pumps, speeds, volumes):
        """
        Установка скорости и целевого объема.
        В заглушке сразу обновляем позиции для упрощения.
        """
        print(f"[MOCK MF] SetSpeedAndVolumeToMove(pumps={pumps}, speeds={speeds}, volumes={volumes})")
        
        # Эмуляция движения (обновляем позиции)
        for i, p in enumerate(pumps):
            vt = float(self.device.syringes[p].parameters.VolumeTick)
            target_ticks = volumes[i] / vt if vt > 0 else 0
            self.positions[p] = target_ticks
            
        self._last_move_time = time.time()
        
    async def ValveChangeOne(self, pump, state):
        """Переключение клапана (0 = работа, 1 = заправка)"""
        self.valve_states[pump] = state
        mode = "FILL" if state == 1 else "WORK"
        print(f"[MOCK MF] ValveChangeOne(pump={pump}, state={state} [{mode}])")
        
    async def GetValveStates(self):
        """Получение состояния клапанов"""
        return self.valve_states.copy()


class MockPrinter:
    """
    ========================================================================
    ЗАГЛУШКА: 3D Printer Controller
    ========================================================================
    Эмулирует перемещения принтера с задержками.
    """
    def __init__(self):
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        self.is_calibrated = False
        
    def setup_mm_absolute(self):
        """Калибровка (абсолютные координаты в мм)"""
        self.is_calibrated = True
        print("[MOCK PRINTER] setup_mm_absolute() - calibrated")
        
    def move_safe(self, z, z_feed=1200.0):
        """
        Перемещение в безопасную зону по Z.
        В заглушке просто меняем координату.
        """
        print(f"[MOCK PRINTER] move_safe(z={z}, feed={z_feed})")
        self.current_z = z
        
    def move_xy(self, x, y, xy_feed=3000.0, *, wait=True):
        """Перемещение по XY"""
        print(f"[MOCK PRINTER] move_xy(x={x}, y={y}, feed={xy_feed})")
        self.current_x = x
        self.current_y = y

    def move_z(self, z, z_feed=1200.0, *, wait=True):
        """Перемещение по Z"""
        print(f"[MOCK PRINTER] move_z(z={z}, feed={z_feed})")
        self.current_z = z

    def wait_moves(self):
        pass

    def get_xyz(self):
        return self.current_x, self.current_y, self.current_z

    def wait_until(self, x=None, y=None, z=None, *, tol=0.8, log=True):
        pos = self.get_xyz()
        if log:
            print(f"[MOCK PRINTER] at XYZ{pos}")
        return pos
        
    def move_home(self):
        """Возврат в домашнюю позицию"""
        print("[MOCK PRINTER] move_home()")
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        
    def get_position(self):
        """Получение текущей позиции"""
        return {
            'x': self.current_x,
            'y': self.current_y,
            'z': self.current_z
        }


# ============================================================================
# УНИВЕРСАЛЬНЫЙ ЗАПУСК (Jupyter + Script)
# ============================================================================

def get_event_loop():
    """
    Получает event loop правильно для любой среды.
    """
    import sys
    import asyncio
    
    # Проверка: запущено ли в Jupyter
    if 'ipykernel' in sys.modules:
        # Jupyter: используем существующий loop
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
    else:
        # Обычный скрипт: создаем новый loop
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
    
    return loop


async def create_mock_system():
    """
    Создание тестовой системы (MF + Printer).
    """
    print("=" * 60)
    print("СОЗДАНИЕ ЗАГЛУШЕК ОБОРУДОВАНИЯ")
    print("=" * 60)
    
    mf = MockMF()
    printer = MockPrinter()
    
    # Инициализация позиций
    print(f"[MOCK] Начальные позиции насосов: {mf.positions}")
    print(f"[MOCK] Начальная позиция принтера: {printer.get_position()}")
    print("=" * 60)
    
    return mf, printer
    
class MockMF:
    """
    ЗАГЛУШКА: Контроллер насосов (MultiFluid)
    С ПРАВИЛЬНОЙ СИМУЛЯЦИЕЙ ВРЕМЕНИ ДВИЖЕНИЯ
    """
    def __init__(self):
        self.device = MockDevice()
        self.positions = {i: 50000.0 for i in range(8)}  # Начальная позиция
        self.is_running = False
        self.valve_states = {i: 0 for i in range(8)}
        
    async def Stop(self, pumps=None):
        self.is_running = False
        print(f"[MOCK MF] Stop({pumps})")
        
    async def Start(self, pumps=None):
        self.is_running = True
        print(f"[MOCK MF] Start({pumps})")
        
    async def GetPositionsMF(self):
        return self.positions.copy()
        
    async def SetSpeedAndVolumeToMove(self, pumps, speeds, volumes):
        """
        === ИСПРАВЛЕНО: ТЕПЕРЬ ЖДЕТ РЕАЛЬНОЕ ВРЕМЯ ДВИЖЕНИЯ ===
        """
        print(f"[MOCK MF] SetSpeedAndVolumeToMove(pumps={pumps}, speeds={speeds}, volumes={volumes})")
        
        # Рассчитываем время движения для каждого насоса
        max_move_time = 0.0
        
        for i, p in enumerate(pumps):
            vt = float(self.device.syringes[p].parameters.VolumeTick)
            cur_ticks = self.positions[p]
            target_ticks = volumes[i] / vt if vt > 0 else 0
            delta_ticks = abs(target_ticks - cur_ticks)
            
            # Скорость в тиках/сек = (мл/с) / (мл/тик)
            speed_ml_s = speeds[i]
            ticks_per_sec = speed_ml_s / vt if vt > 0 and speed_ml_s > 0 else 100
            
            # Время движения = расстояние / скорость
            move_time = delta_ticks / ticks_per_sec if ticks_per_sec > 0 else 0
            
            print(f"  [MOCK MF] Pump {p}: {cur_ticks:.0f} -> {target_ticks:.0f} ticks | "
                  f"{delta_ticks:.0f} ticks | {speed_ml_s} мкл/с | ~{move_time:.1f}s")
            
            max_move_time = max(max_move_time, move_time)
        
        # === ЖДЕМ РЕАЛЬНОЕ ВРЕМЯ ДВИЖЕНИЯ ===
        print(f"[MOCK MF] Waiting {max_move_time:.1f}s for movement...")
        await asyncio.sleep(max_move_time)
        
        # Обновляем позиции ПОСЛЕ завершения движения
        for i, p in enumerate(pumps):
            vt = float(self.device.syringes[p].parameters.VolumeTick)
            self.positions[p] = volumes[i] / vt if vt > 0 else 0
            
        print(f"[MOCK MF] Movement completed. New positions: {self.positions}")
        
    async def ValveChangeOne(self, pump, state):
        self.valve_states[pump] = state
        mode = "FILL" if state == 1 else "WORK"
        print(f"[MOCK MF] ValveChangeOne(pump={pump}, state={state} [{mode}])")
        
import asyncio

class MockSyringe:
    def __init__(self, volume_tick=0.1):
        self.parameters = type('Parameters', (), {'VolumeTick': volume_tick})()

class MockDevice:
    def __init__(self, num_syringes=8):
        self.syringes = [MockSyringe(volume_tick=0.1) for _ in range(num_syringes)]
        self.active_syringes = [1, 1, 1, 1, 0, 0, 0, 0]

class MockMF:
    def __init__(self):
        self.device = MockDevice()
        self.positions = {i: 50000.0 for i in range(8)}
        self.is_running = False
        self.valve_states = {i: 0 for i in range(8)}
        
    async def Stop(self, pumps=None):
        self.is_running = False
        print(f"[MOCK MF] Stop({pumps})")
        await asyncio.sleep(0.01)  # ← КРИТИЧНО!
        
    async def Start(self, pumps=None):
        self.is_running = True
        print(f"[MOCK MF] Start({pumps})")
        await asyncio.sleep(0.01)  # ← КРИТИЧНО!
        
    async def GetPositionsMF(self):
        await asyncio.sleep(0.01)  # ← КРИТИЧНО!
        return self.positions.copy()
        
    async def SetSpeedAndVolumeToMove(self, pumps, speeds, volumes):
        print(f"[MOCK MF] SetSpeedAndVolumeToMove(pumps={pumps})")
        await asyncio.sleep(0.1)  # ← КРИТИЧНО!
        for i, p in enumerate(pumps):
            vt = float(self.device.syringes[p].parameters.VolumeTick)
            self.positions[p] = volumes[i] / vt if vt > 0 else 0
            
    async def ValveChangeOne(self, pump, state):
        self.valve_states[pump] = state
        print(f"[MOCK MF] ValveChangeOne(pump={pump}, state={state})")
        await asyncio.sleep(0.01)  # ← КРИТИЧНО!

class MockPrinter:
    def __init__(self):
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        
    def setup_mm_absolute(self):
        print("[MOCK PRINTER] setup_mm_absolute() - calibrated")
        
    def move_safe(self, z, z_feed=1200.0):
        print(f"[MOCK PRINTER] move_safe(z={z})")
        self.current_z = z
        
    def move_xy(self, x, y, xy_feed=3000.0, *, wait=True):
        print(f"[MOCK PRINTER] move_xy(x={x}, y={y})")
        self.current_x = x
        self.current_y = y

    def move_z(self, z, z_feed=1200.0, *, wait=True):
        print(f"[MOCK PRINTER] move_z(z={z})")
        self.current_z = z

    def wait_moves(self):
        pass

    def get_xyz(self):
        return self.current_x, self.current_y, self.current_z

    def wait_until(self, x=None, y=None, z=None, *, tol=0.8, log=True):
        return self.get_xyz()