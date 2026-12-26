"""Create yearly station-to-station trip proportions from raw CSV data.

Run from any directory with ``python real_case/aggregate_raw_trips.py``.
"""

import argparse
import ast
import csv
import json
import math
import re
import zipfile
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np
import pandas as pd


REAL_CASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = REAL_CASE_DIR / "data" / "raw"
DEFAULT_STATIONS_FILE = DEFAULT_RAW_DIR / "bicimadstations.geojson"
DEFAULT_OUTPUT_DIR = REAL_CASE_DIR / "data" / "processed"
CHUNK_SIZE = 250_000
MAX_STATION_DISTANCE = 0.01
TRIP_COLUMNS = (
    "fecha",
    "trip_minutes",
    "station_unlock",
    "station_lock",
    "unlock_station_name",
    "lock_station_name",
    "geolocation_unlock",
    "geolocation_lock",
)


def _csv_sources(folder: Path) -> Iterator[tuple[str, BinaryIO]]:
    for path in sorted(folder.rglob("*")):
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            with path.open("rb") as stream:
                yield str(path), stream
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    if (
                        not name.lower().endswith(".csv")
                        or "__macosx" in name.lower()
                        or Path(name).name.startswith("._")
                    ):
                        continue
                    with archive.open(name) as stream:
                        yield f"{path}!{name}", stream


def _column_positions(
    stream: BinaryIO,
    source: str,
) -> tuple[tuple[int, ...], int] | None:
    header_line = stream.readline()
    if not header_line:
        return None
    header = next(
        csv.reader([header_line.decode("utf-8-sig")], delimiter=";")
    )
    missing = set(TRIP_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")

    data_field_count = None
    while line := stream.readline():
        fields = next(csv.reader([line.decode("utf-8-sig")], delimiter=";"))
        if any(value.strip() for value in fields):
            data_field_count = len(fields)
            break
    if data_field_count is None:
        return None

    extra_fields = data_field_count - len(header)
    if extra_fields < 0:
        raise ValueError(f"{source} has fewer data fields than header fields")
    if extra_fields:
        if extra_fields != 2 or "idTrileet" not in header:
            raise ValueError(
                f"{source} has an unsupported CSV header/data mismatch"
            )
        shift_after = header.index("idTrileet")
    else:
        shift_after = len(header)

    positions = []
    for column in TRIP_COLUMNS:
        header_position = header.index(column)
        if header_position > shift_after:
            header_position += extra_fields
        positions.append(header_position)

    stream.seek(0)
    return tuple(positions), data_field_count


def _read_trip_chunks(
    stream: BinaryIO,
    source: str,
    chunk_size: int,
) -> Iterator[pd.DataFrame]:
    header = stream.readline().decode("utf-8-sig")
    stream.seek(0)
    if header.startswith("fecha,idTripeet,trip_minutes,"):
        yield from _read_malformed_trip_chunks(stream, source, chunk_size)
        return

    schema = _column_positions(stream, source)
    if schema is None:
        return
    positions, field_count = schema

    chunks = pd.read_csv(
        stream,
        sep=";",
        header=None,
        skiprows=1,
        names=list(range(field_count)),
        usecols=list(positions),
        chunksize=chunk_size,
        dtype=str,
        encoding="utf-8-sig",
    )
    rename = dict(zip(positions, TRIP_COLUMNS))
    for chunk in chunks:
        yield chunk.rename(columns=rename)[list(TRIP_COLUMNS)]


def _read_malformed_trip_chunks(
    stream: BinaryIO,
    source: str,
    chunk_size: int,
) -> Iterator[pd.DataFrame]:
    date_pattern = re.compile(r'^"?(\d{4}-\d{2}-\d{2})')
    duration_pattern = re.compile(
        r'^"?\d{4}-\d{2}-\d{2},[^,]*,\d+,\d+,(\d+(?:\.\d+)?)'
    )
    coordinate_pattern = re.compile(
        r'\[\s*(-?\d[\d.;]*)\s*,\s*;*"?(-?\d[\d.;]*)'
    )
    route_pattern = re.compile(
        r',\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2},(\d+),\d+,(.*),(\d+),\d+,'
    )

    stream.readline()
    rows = []
    for line_number, raw_line in enumerate(stream, start=2):
        line = raw_line.decode("utf-8-sig").strip()
        if not line or not line.replace(";", "").replace(",", ""):
            continue
        date_match = date_pattern.match(line)
        if date_match is None:
            raise ValueError(f"{source} has an unreadable row at line {line_number}")

        duration_match = duration_pattern.match(line)
        route_match = route_pattern.search(line)
        coordinates = coordinate_pattern.findall(line)
        point_strings = [
            repr(
                {
                    "coordinates": [
                        float(longitude.replace(";", "")),
                        float(latitude.replace(";", "")),
                    ]
                }
            )
            for longitude, latitude in coordinates[:2]
        ]
        point_strings.extend([None] * (2 - len(point_strings)))
        rows.append(
            {
                "fecha": date_match.group(1),
                "trip_minutes": (
                    float(duration_match.group(1))
                    if duration_match is not None
                    else None
                ),
                "station_unlock": (
                    route_match.group(1) if route_match is not None else None
                ),
                "station_lock": (
                    route_match.group(3) if route_match is not None else None
                ),
                "unlock_station_name": None,
                "lock_station_name": None,
                "geolocation_unlock": point_strings[0],
                "geolocation_lock": point_strings[1],
            }
        )
        if len(rows) >= chunk_size:
            yield pd.DataFrame.from_records(rows, columns=TRIP_COLUMNS)
            rows.clear()
    if rows:
        yield pd.DataFrame.from_records(rows, columns=TRIP_COLUMNS)


def _station_key(value: object) -> str | None:
    if pd.isna(value):
        return None
    key = str(value).strip()
    if not key:
        return None
    try:
        number = float(key)
    except ValueError:
        return key.upper()
    if math.isfinite(number) and number.is_integer():
        return str(int(number))
    return key.upper()


def _load_station_coordinates(stations_file: Path) -> np.ndarray:
    data = json.loads(stations_file.read_text(encoding="utf-8"))
    features = data["features"]
    coordinates = np.asarray(
        [feature["geometry"]["coordinates"] for feature in features],
        dtype=float,
    )
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not len(coordinates):
        raise ValueError(f"No stations found in {stations_file}")
    return coordinates


def _station_identity(
    station_id: object,
    station_name: object,
    year: object,
) -> tuple[int, str | None, str | None] | None:
    if pd.isna(year):
        return None
    station_key = _station_key(station_id)
    if pd.isna(station_name):
        name_key = None
    else:
        name_key = " ".join(str(station_name).strip().casefold().split()) or None
    if station_key is None and name_key is None:
        return None
    return int(year), station_key, name_key


def _resolve_station_indices(
    identities: pd.Series,
    locations: pd.Series,
    eligible: pd.Series,
    station_coordinates: np.ndarray,
    index_cache: dict[tuple[int, str | None, str | None], int],
    index_cache_by_id: dict[tuple[int, str], int],
    source: str,
) -> pd.Series:
    for position in np.flatnonzero((eligible & identities.notna()).to_numpy()):
        identity = identities.iloc[position]
        if identity in index_cache:
            continue
        year, station_id, _ = identity
        if station_id is not None:
            cached_index = index_cache_by_id.get((year, station_id))
            if cached_index is not None:
                index_cache[identity] = cached_index
                continue
        location = locations.iloc[position]
        if pd.isna(location):
            continue
        try:
            point = ast.literal_eval(str(location))["coordinates"]
            point = np.asarray(point, dtype=float)
        except (KeyError, TypeError, ValueError, SyntaxError) as error:
            raise ValueError(
                f"{source} has an invalid station coordinate: {location!r}"
            ) from error
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError(
                f"{source} has an invalid station coordinate: {location!r}"
            )
        longitude_scale = math.cos(math.radians(point[1]))
        distance_offsets = station_coordinates - point
        distance_offsets[:, 0] *= longitude_scale
        distances = np.sum(distance_offsets**2, axis=1)
        station_index = int(np.argmin(distances))
        if distances[station_index] > MAX_STATION_DISTANCE**2:
            continue
        index_cache[identity] = station_index
        if station_id is not None:
            id_key = (year, station_id)
            previous_index = index_cache_by_id.setdefault(id_key, station_index)
            if previous_index != station_index:
                raise ValueError(
                    f"{source} maps station {station_id} in {year} "
                    "to multiple GeoJSON features"
                )
    return identities.map(index_cache)


def aggregate_raw_trips(
    raw_dir: Path,
    stations_file: Path = DEFAULT_STATIONS_FILE,
    chunk_size: int = CHUNK_SIZE,
) -> dict[int, np.ndarray]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    station_coordinates = _load_station_coordinates(stations_file)
    station_count = len(station_coordinates)
    counts_by_year: dict[int, np.ndarray] = {}
    index_cache: dict[tuple[int, str | None, str | None], int] = {}
    index_cache_by_id: dict[tuple[int, str], int] = {}
    found_csv = False

    for source, stream in _csv_sources(raw_dir):
        found_csv = True
        for chunk in _read_trip_chunks(stream, source, chunk_size):
            durations = pd.to_numeric(chunk["trip_minutes"], errors="coerce")
            dates = pd.to_datetime(chunk["fecha"], errors="coerce")
            eligible = durations.gt(3) & dates.notna()
            if not eligible.any():
                continue
            years = dates.dt.year

            origin_identities = pd.Series(
                [
                    _station_identity(station_id, station_name, year)
                    for station_id, station_name, year in zip(
                        chunk["station_unlock"],
                        chunk["unlock_station_name"],
                        years,
                    )
                ],
                index=chunk.index,
                dtype=object,
            )
            destination_identities = pd.Series(
                [
                    _station_identity(station_id, station_name, year)
                    for station_id, station_name, year in zip(
                        chunk["station_lock"],
                        chunk["lock_station_name"],
                        years,
                    )
                ],
                index=chunk.index,
                dtype=object,
            )
            routed = (
                eligible
                & origin_identities.notna()
                & destination_identities.notna()
            )
            if not routed.any():
                continue

            origin_indices = _resolve_station_indices(
                origin_identities,
                chunk["geolocation_unlock"],
                eligible,
                station_coordinates,
                index_cache,
                index_cache_by_id,
                source,
            )
            destination_indices = _resolve_station_indices(
                destination_identities,
                chunk["geolocation_lock"],
                eligible,
                station_coordinates,
                index_cache,
                index_cache_by_id,
                source,
            )
            unresolved = routed & (
                origin_indices.isna() | destination_indices.isna()
            )
            if unresolved.any():
                raise ValueError(
                    f"{source} has station trips without usable coordinates"
                )

            for year in years.loc[routed].unique():
                year_mask = routed & years.eq(year)
                origin_values = origin_indices.loc[year_mask].to_numpy(dtype=int)
                destination_values = destination_indices.loc[year_mask].to_numpy(
                    dtype=int
                )
                flat_indices = origin_values * station_count + destination_values
                yearly_counts = np.bincount(
                    flat_indices, minlength=station_count * station_count
                ).reshape(station_count, station_count)
                year = int(year)
                if year not in counts_by_year:
                    counts_by_year[year] = np.zeros_like(yearly_counts)
                counts_by_year[year] += yearly_counts

    if not found_csv:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")
    if not counts_by_year:
        raise ValueError("No station-to-station trips longer than 3 minutes found")
    return counts_by_year


def write_yearly_aggregations(
    counts_by_year: dict[int, np.ndarray],
    output_dir: Path,
) -> dict[int, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {}
    for year, counts in sorted(counts_by_year.items()):
        total_trips = int(counts.sum())
        if total_trips == 0:
            raise ValueError(f"No qualifying trips found for {year}")
        station_count = len(counts)
        aggregation = pd.DataFrame(
            {
                "Origin": np.repeat(np.arange(station_count), station_count),
                "End": np.tile(np.arange(station_count), station_count),
                "num_travels": counts.ravel() / total_trips,
            }
        )
        output_path = output_dir / f"overall_aggregation_{year}.csv"
        aggregation.to_csv(output_path, index=False)
        output_paths[year] = output_path
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--stations", type=Path, default=DEFAULT_STATIONS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    counts_by_year = aggregate_raw_trips(
        args.raw_dir,
        stations_file=args.stations,
        chunk_size=args.chunk_size,
    )
    output_paths = write_yearly_aggregations(counts_by_year, args.output_dir)
    for year, path in output_paths.items():
        print(f"{year}: {int(counts_by_year[year].sum())} trips -> {path}")


if __name__ == "__main__":
    main()
