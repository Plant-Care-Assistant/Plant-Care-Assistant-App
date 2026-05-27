CREATE TABLE IF NOT EXISTS sensor_data (
    id SERIAL PRIMARY KEY,
    temperature NUMERIC(5, 2),          -- temperatura powietrza (°C), z DHT22
    humidity NUMERIC(5, 2),             -- wilgotność powietrza (%), z DHT22
    humidity_lvl humidity_level,        -- wilgotność gleby: ENUM 'low'/'medium'/'high', z czujnika gleby
    light_lvl light_level,              -- nasłonecznienie: ENUM 'low'/'medium'/'high', z LDR
    measured_at TIMESTAMPTZ NOT NULL    -- Czas z Azure Event Hub
);

-- Indeks dla wydajności przy pobieraniu danych historycznych
CREATE INDEX IF NOT EXISTS idx_measured_at ON sensor_data (measured_at DESC);