from datetime import date, timedelta


MODELS = ("Лада Ларгус", "ГАЗ Соболь", "УАЗ Патриот", "ВАЗ Веста")
SURNAMES = ("Учебнов", "Макетов", "Примерцев", "Вымышленцев")
GIVEN = ("Иван", "Алексей", "Павел", "Роман")
PATRONYMICS = ("Сергеевич", "Андреевич", "Олегович", "Михайлович")


def field_values(rng, index, error=None):
    day = date(2031, 1, 1) + timedelta(days=rng.randrange(365))
    duration = rng.choice((360, 390, 420, 450, 480, 510, 540))
    departure = rng.randrange(6 * 60, 9 * 60, 5)
    returned = departure + duration
    odometer = rng.randrange(18000, 185000)
    distance = rng.randrange(28, 331)
    letters = lambda: rng.choice("АВЕКМНОРСТУХ")
    plate = f"{letters()}{rng.randrange(1, 1000):03d}{letters()}{letters()} 00"
    driver = f"{rng.choice(SURNAMES)} {rng.choice(GIVEN)} {rng.choice(PATRONYMICS)}"
    if index % 5 == 4:
        driver = None

    def clock(minutes):
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    if error not in (None, "distance_mismatch", "hours_mismatch", "odometer_reversed"):
        raise ValueError("Unsupported controlled error")
    end = odometer - distance if error == "odometer_reversed" else odometer + distance
    return {
        "doc_date": day.strftime("%d.%m.%Y"),
        "vehicle_model": rng.choice(MODELS),
        "vehicle_plate": plate,
        "odometer_start": str(odometer),
        "odometer_end": str(end),
        "distance_km": str(distance + (10 if error == "distance_mismatch" else 0)),
        "departure_time": clock(departure),
        "return_time": clock(returned),
        "working_hours": clock(duration + (30 if error == "hours_mismatch" else 0)),
        "driver_name": driver,
    }
