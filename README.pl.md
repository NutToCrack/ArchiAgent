# Archi

[English](README.md)

Archi prowadzi model z Archicada lub Revita, albo miejsce w Polsce, do wydrukowanej makiety architektonicznej
na drukarce Creality. Całą drogę prowadzi jedna rozmowa z Claude: sprawdzenie eksportu albo pobranie terenu,
plan wydruku, przygotowanie części do druku, kontrola, podglądy i rozmieszczenie na stole drukarki. Każdy krok,
którego nie da się cofnąć, zatwierdza człowiek. Działa na planie Claude Pro przez lokalne serwery MCP, więc nie
potrzeba klucza API.

Ten plik opisuje instalację i używanie Archi. Szczegóły techniczne (narzędzia, folder zadań, różnice względem
specyfikacji, praca nad kodem) są w angielskim [README.md](README.md).

## Stan

| Część | Stan |
|---|---|
| Skill `printing-architectural-models` (druk budynków) | Gotowy |
| Skill `preparing-site-models` (modele terenu) | Prototyp |
| Serwer MCP `archi-print-prep` | Narzędzia do budynków sprawdzone na wygenerowanych modelach IFC; narzędzia terenowe na danych syntetycznych, dwóch miejscach w Warszawie i jednym w Markach |
| Serwer MCP `archi-slicer` | Jeszcze nie ma. Do tego czasu pliki płyt kroi się w Creality Print |
| Serwer MCP `archi-printer` (Moonraker) | Jeszcze nie ma. Do tego czasu ustawienia drukarki w pluginie nie są używane |

Jeszcze niesprawdzone: prawdziwe eksporty z Archicada 30 i Revita 2027 (testy używają wygenerowanych modeli
IFC4) oraz prawdziwy wydruk (minimalne grubości ścianek i szczelin to nieskalibrowane wartości domyślne).

## Instalacja w Claude Code

### Prompt konfiguracyjny

Wklej to do Claude Code (terminal, VS Code albo zakładka Code w aplikacji desktopowej), a Claude zrobi
instalację:

```text
Zainstaluj mi plugin Archi z https://github.com/NutToCrack/ArchiAgent. Rozmawiaj ze mną po polsku.

1. Sprawdź, czy jest zainstalowany uv (`uvx --version`). Jeśli nie, zainstaluj go: `winget install astral-sh.uv`
   na Windows, `brew install uv` na macOS, `curl -LsSf https://astral.sh/uv/install.sh | sh` na Linuksie.
2. Znajdź polecenie Claude Code: `claude` w PATH, a jeśli go nie ma, najnowszy
   `anthropic.claude-code-*/resources/native-binary/claude` (`claude.exe` na Windows) w
   `~/.vscode/extensions/`. Jeśli go nie ma, zatrzymaj się i powiedz mi, żebym sam wpisał
   `/plugin marketplace add NutToCrack/ArchiAgent`, a potem `/plugin install archi@archi-tools`.
3. Zapytaj mnie, gdzie Archi ma trzymać swoje pliki, proponując `~/Archi/jobs`, i utwórz ten folder.
4. Zapytaj mnie wprost: „Jaką masz drukarkę 3D i jaką średnicę dyszy?” Archi ma profile dla Creality K2
   (`creality-k2-0.4`) i K2 Pro (`creality-k2-pro-0.4`), obie z dyszą 0,4 mm. Dla każdej innej drukarki albo
   dyszy zapytaj też o pole robocze (X × Y × Z w mm), a potem dopisz ją do `printers.json` w folderze zadań,
   zachowując profile, które już tam są, jako
   {"<krótki-id>": {"name": "<marka, model, dysza>", "bed_mm": [X, Y, Z], "nozzle_mm": <dysza>}}
5. Archi ma pisać raporty i podglądy po polsku: użyj kodu języka pl.
6. Zainstaluj Archi z tymi odpowiedziami:
   claude plugin install archi --marketplace NutToCrack/ArchiAgent --config jobs_dir=<pełna ścieżka folderu> --config printer=<id profilu> --config language=pl
   Jeśli Archi jest już zainstalowane, uruchom zamiast tego `claude plugin update archi@archi-tools` i zapisz
   trzy ustawienia przez `claude plugin configure archi@archi-tools --values-stdin`. Adres drukarki i klucz
   API zostaw puste; na razie nic ich nie używa.
7. Uruchom `claude mcp list` i sprawdź, czy `plugin:archi:archi-print-prep` ma stan Connected. Pierwsze
   uruchomienie pobiera pakiety Pythona i może potrwać minutę lub dwie. Jeśli uvx nie jest widoczny, bo uv
   dopiero co się zainstalował, powiedz mi o tym; naprawi to restart z kroku 8.
8. Powiedz mi, żebym zrestartował Claude Code, żeby plugin się wczytał, i podaj jedno przykładowe polecenie.
```

Drukarki bez wbudowanego profilu trafiają do `printers.json` w folderze zadań. Format i to, jak z dyszy
wynikają minimalne grubości ścianek i szczelin, opisuje
[print-rules.md](skills/printing-architectural-models/references/print-rules.md) (po angielsku).

### Ręcznie

1. Zainstaluj [uv](https://docs.astral.sh/uv/), który uruchamia serwer w Pythonie: `winget install astral-sh.uv`
   na Windows, `brew install uv` na macOS. Potem otwórz nowy terminal, żeby `uvx` był w PATH. uv sam pobierze
   Pythona 3.12, jeśli go nie ma.
2. W sesji Claude Code dodaj marketplace i zainstaluj plugin:
   ```
   /plugin marketplace add NutToCrack/ArchiAgent
   /plugin install archi@archi-tools
   ```
3. Gdy Claude Code zapyta, ustaw folder zadań, id profilu drukarki (na przykład `creality-k2-0.4`) i język
   raportów (`pl`). Można to zmienić później przez `/plugin configure archi@archi-tools`.
4. Uruchom `/mcp` i sprawdź, czy `plugin:archi:archi-print-prep` jest połączony. Pierwsze uruchomienie pobiera
   pakiety Pythona, około minuty.

## Aplikacja desktopowa Claude (czat)

Czat nie obsługuje pluginów: potrzebuje serwera MCP w konfiguracji aplikacji i osobno wgranych skilli.

1. Uruchom `servers/print_prep/.venv/Scripts/python scripts/build_claude_app.py --language pl`, dodając
   `--printer <id profilu>`, jeśli chcesz. Skrypt zapisuje `dist/claude_desktop_config.json` i po jednym pliku
   zip na skill w `dist/skills/`.
2. W aplikacji otwórz Settings > Developer > Edit Config, wklej wpis `mcpServers`, zapisz, a potem zamknij
   aplikację całkowicie (także z ikony w zasobniku) i uruchom ją ponownie.
3. W Settings > Capabilities włącz wykonywanie kodu (skille go potrzebują), a potem wgraj oba pliki zip w
   sekcji Skills.

## Użycie

1. Wyeksportuj IFC z Archicada albo Revita do `<folder zadań>/inbox/`. Skill zna kroki eksportu z obu programów.
2. Poproś Claude, na przykład: „Przygotuj mój dom do druku w skali 1:200 na K2, ze zdejmowanymi stropami”.
3. Claude zatrzymuje się trzy razy: po planie (skala i poprawki), po podglądach (przygotowane części) oraz,
   gdy powstaną serwery slicera i drukarki, przed startem wydruku.

### Skala

- Dowolna skala od 1:20 do 1:5000, nie tylko 1:100, 1:200 i 1:500. Ustawienia, których nie podasz, biorą się
  z najbliższej skali bazowej, więc 1:150 działa jak 1:200, a 1:1000 jak 1:500.
- „Jak największa, żeby się zmieściła”: Archi wybiera największą skalę, w której każda część mieści się na
  stole drukarki.
- „Około 30 cm długości”: Archi dobiera skalę do tego wymiaru.
- Każdy plan podaje też najbliższą skalę standardową (1:50, 1:100, 1:200, 1:250, 1:500…).

## Modele terenu (prototyp)

Poproś Claude o model terenu albo otoczenia działki, adresu lub obszaru w Polsce. Archi pobiera:

- wysokości terenu z numerycznego modelu terenu GUGiK (siatka 1 m);
- budynki z wysokościami ze skaningu laserowego (GUGiK LoD1, obrysy z BDOT10k);
- jezdnie z pomierzonymi szerokościami (BDOT10k);
- granicę działki (ULDK).

To jedyne narzędzie Archi, które łączy się z internetem, i wysyła tylko modelowany obszar. Z tych danych Archi
buduje makietę do druku w skali od 1:100 do 1:5000 albo eksportuje teren w rzeczywistej wielkości, w metrach,
do Revita, Archicada, Blendera i FreeCAD-a (`site.ifc`, `site.dxf`, `site.obj`, `terrain-points.csv`).
Instrukcja otwierania plików jest w `README.txt` obok nich.

## Języki

- **Rozmowa:** w dowolnym języku. Claude odpowiada w języku, w którym piszesz, a skille rozpoznają prośby w
  każdym języku.
- **Pliki, które pisze Archi** (`report.md`, tytuły podglądów, `README.txt` terenu oraz podsumowania i uwagi,
  które Claude Ci przekazuje): w języku z ustawienia `language`. Angielski (`en`) i polski (`pl`) mają
  sprawdzone tłumaczenia, z polską odmianą liczebników i przecinkiem dziesiętnym. Dla innych języków pliki są
  po angielsku, a Claude tłumaczy to, co Ci pokazuje, i może zapisać przetłumaczoną kopię raportu.
- **Bez tłumaczenia w każdym języku:** nazwy narzędzi i opcji, klasy IFC, nazwy plików oraz komunikaty błędów
  (Claude wyjaśnia je w Twoim języku).
- **Podglądy** używają dołączonej czcionki DejaVu Sans, która ma polskie, niemieckie, cyrylickie i greckie
  litery.
