# Archi

[English](README.md)

Archi to pomocnik architekta w Claude. Jego główne zadanie to **otoczenie projektu**: z danych otwartych buduje
teren, budynki, ulice, zieleń, działki i plan miejscowy dla miejsca w Polsce — jako CAD do własnego programu,
jako mapę w skali albo jako makietę do druku. Prowadzi też eksport z Archicada lub Revita do części gotowych do
druku. Każdą drogę prowadzi jedna rozmowa, a każdy krok, którego nie da się cofnąć, zatwierdza człowiek. Działa
na planie Claude Pro przez lokalne serwery MCP, więc nie potrzeba klucza API.

Kierunek i kolejność prac opisuje [plan przebudowy](docs/remodel-plan.md): najpierw otoczenie, potem geometria
z rysunków, szkiców i zdjęć, potem druk na dowolnej drukarce, nie tylko Creality.

Ten plik opisuje instalację i używanie Archi. Szczegóły techniczne (narzędzia, folder zadań, różnice względem
specyfikacji, praca nad kodem) są w angielskim [README.md](README.md).

## Stan

| Część | Stan |
|---|---|
| Skill `building-site-context` (otoczenie projektu) | Prototyp |
| Skill `printing-architectural-models` (druk budynków) | Gotowy |
| Komenda `/archi:update` (aktualizacja) | Windows: aktualizuje, mówi, co nowego, i restartuje aplikację desktopową. macOS i Linux: aktualizuje, a Claude restartujesz sam |
| Serwer MCP `archi` | Narzędzia do budynków sprawdzone na wygenerowanych modelach IFC; narzędzia terenowe na danych syntetycznych, dwóch miejscach w Warszawie i jednym w Markach |
| Serwer MCP `archi-image` (rysunki → model) | Działa na rysunkach wektorowych (DXF, PDF z CAD-a), sprawdzony na wygenerowanych rzutach; ścieżka rastrowa wymaga dodatku `scans` i nie jest sprawdzona na prawdziwych skanach |
| Skill `modelling-from-drawings` (model z rysunków) | Prototyp |
| Przeglądarka Archi (wyniki w czacie) | Działa w aplikacji desktopowej Claude; od 0.5.1 nie potrzebuje wywołań do serwera, sprawdzona z atrapą aplikacji, która ich odmawia tak jak aplikacja |
| Projekty (`/archi:project`) | Działa: projekt wiąże teren, model i wydruk, a strona projektu otwiera się z aplikacji ustawień |
| Biblioteka elementów otoczenia | Działa: własne siatki w prawdziwej skali, wstawiane na teren. Archi nie dostarcza żadnych modeli |
| Serwer MCP `archi-slicer`: kroi w twoim slicerze, przygotowuje części pod żywicę | Pięć slicerów sterowanych bez okna; sprawdzone tutaj na silniku Cury (Creality Slicer 4.8.2). Archi nie pisze profili druku: PrusaSlicer i Cura potrzebują twojego |
| Serwer MCP `archi-printer`: wysyła zadanie na twoją maszynę | Steruje Moonrakerem, PrusaLinkiem i OctoPrintem. Sprawdzony na atrapie odpowiadającej jak każde z tych API, nigdy na prawdziwej drukarce; Bambu po LAN-ie nie jest obsługiwane |
| Paczka dla drukarni (`make_print_pack`) | Działa: części, płyty, podglądy i karta zlecenia w jednym zipie |
| Serwer MCP `archi-compliance`: budynek wobec przepisów | Reguły sytuowania i wskaźników planu dla WT 2026 i WT 2002, każda dostarczona jako niezweryfikowana, więc tylko ostrzega; sprawdzony na wygenerowanych modelach i syntetycznym terenie, nie na prawdziwym projekcie budowlanym |

Jeszcze niesprawdzone: dane terenowe względem Geoportalu dla prawdziwej działki, prawdziwe eksporty z
Archicada 30 i Revita 2027 (testy używają wygenerowanych modeli IFC4) oraz prawdziwy wydruk (minimalne grubości
ścianek i szczelin to nieskalibrowane wartości domyślne).

Polska oraz Lombardia we Włoszech: podaj adres i że to Lombardia, albo punkt (szerokość i długość). Teren ma tam
oczko 5 m, budynki i zieleń pochodzą z regionalnej bazy topograficznej, działki z włoskiego katastru, a strefy z
planów gminnych (PGT); linie pasów i przejścia są tylko wyliczane z OpenStreetMap; nie ma kształtów dachów ani sprawdzania przepisów. Szczegóły:
[README.md](README.md#lombardy). Inne miejsca są [odłożone, nie odrzucone](docs/remodel-plan.md#r2-beyond-poland):
Archi odrzuca je z wyjaśnieniem, zamiast obsłużyć źle.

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
7. Uruchom `claude mcp list` i sprawdź, czy `plugin:archi:archi` ma stan Connected. Pierwsze
   uruchomienie pobiera pakiety Pythona i może potrwać minutę lub dwie. Jeśli uvx nie jest widoczny, bo uv
   dopiero co się zainstalował, powiedz mi o tym; naprawi to restart z kroku 8.
8. Powiedz mi, żebym zrestartował Claude Code, żeby plugin się wczytał, i żebym z Archi pracował dopiero po
   restarcie: do tego czasu ta rozmowa używa poprzedniej wersji. Podaj jedno przykładowe polecenie.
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
4. Uruchom `/mcp` i sprawdź, czy `plugin:archi:archi` jest połączony. Pierwsze uruchomienie pobiera
   pakiety Pythona, około minuty.

### Aktualizacja

Wpisz `/archi:update` w Claude Code albo poproś Claude o aktualizację Archi. Claude pobierze nową wersję z GitHuba
i powie, co w niej nowego. Rozmowa działa na wersji, z którą wystartowała, więc potem Claude się restartuje:
- w aplikacji desktopowej na Windows Claude zamknie aplikację i otworzy ją ponownie; potem napisz wiadomość, żeby
  kontynuować;
- w VS Code lub terminalu Claude poprosi o nową rozmowę albo ponowne uruchomienie Claude Code.

**Automatycznie.** Na początku sesji Archi sprawdza, czy jest nowsza wersja, najwyżej raz dziennie, i instaluje ją
w tle; następna sesja raz powie, że jest gotowa, a załaduje ją po ponownym uruchomieniu Claude. Archi nigdy samo nie
restartuje Claude. Wyłączenie: ustaw `ARCHI_AUTO_UPDATE=0` albo utwórz pusty plik `auto-update.off` w
`~/.claude/plugins/data/archi-archi-tools/`.

Instalacje starsze niż 0.8.1 nie mają jeszcze tej komendy. Zaktualizuj je raz ręcznie:
`claude plugin marketplace update archi-tools`, potem `claude plugin update archi@archi-tools`, potem uruchom
Claude ponownie.

## Aplikacja z ustawieniami (bez tokenów)

Folder zadań, drukarkę, język i adres drukarki ustawisz bez pytania Claude, więc zmiana nie kosztuje tokenów.
Uruchom `Archi-settings.cmd` w tym folderze (wymaga uv) albo `archi-settings` ze środowiska serwera. Otworzy
się strona w przeglądarce, obsługiwana tylko z Twojego komputera (127.0.0.1, jednorazowy token w adresie).
Możesz wybrać drukarkę, dodać własną (nazwa, rozmiar stołu, dysza) i zmienić język. Wybory trafiają do
`~/Archi/settings.json`, mają pierwszeństwo przed ustawieniami wtyczki (zostają jako zapasowe) i działają od
następnego wywołania narzędzia, bez restartu. Własne drukarki trafiają do `printers.json` w folderze zadań.

## Aplikacja desktopowa Claude (czat)

Czat nie obsługuje pluginów: potrzebuje serwera MCP w konfiguracji aplikacji i osobno wgranych skilli.

1. Uruchom `servers/archi/.venv/Scripts/python scripts/build_claude_app.py --language pl`, dodając
   `--printer <id profilu>`, jeśli chcesz. Skrypt zapisuje `dist/claude_desktop_config.json` i po jednym pliku
   zip na skill w `dist/skills/`.
2. W aplikacji otwórz Settings > Developer > Edit Config, wklej wpis `mcpServers`, zapisz, a potem zamknij
   aplikację całkowicie (także z ikony w zasobniku) i uruchom ją ponownie.
3. W Settings > Capabilities włącz wykonywanie kodu (skille go potrzebują), a potem wgraj oba pliki zip w
   sekcji Skills.

## Wyniki w czacie

W aplikacjach, które pokazują MCP Apps (aplikacja desktopowa Claude, claude.ai), wyniki `build_site`,
`prepare_model`, `check_printability`, `render_preview`, `make_site_map` i `export_job` otwierają też
przeglądarkę Archi pod wywołaniem narzędzia, więc nie trzeba zaglądać do folderu zadania:

- model w 3D: przeciągnij, by obrócić, kółkiem przybliż, widoki aksonometria, z góry i z przodu, rozsuwanie
  kondygnacji budynku;
- po kontroli ten sam model pokolorowany grubością (czerwone poniżej minimalnej ścianki, niebieskie szczeliny,
  które się zleją);
- podglądy oraz każda strona mapy;
- płyty: każdy stół z częściami ułożonymi tak jak w eksporcie.

To, co pokazuje przeglądarka, przychodzi razem z wynikiem narzędzia, w części, której Claude nie czyta
(`_meta`), i tylko do aplikacji, które pokazują MCP Apps, więc nie zużywa tokenów, a terminal nie dostaje nic
więcej. Duże modele przychodzą z mniejszą liczbą trójkątów (najwyżej 80 000, poniżej 1 MB); pliki zachowują
wszystkie. Aplikacja desktopowa Claude nie pozwala przeglądarce wywoływać Archi, więc jej przyciski plików
(Otwórz PDF, Otwórz w slicerze, Pokaż w folderze) zamieniają się w pełną ścieżkę pliku z przyciskiem kopiowania;
w aplikacjach, które przekazują te wywołania, otwierają plik albo jego folder. Aplikacja może raz zapytać o
zgodę, zanim pokaże przeglądarkę.

## Użycie

1. Wyeksportuj IFC z Archicada albo Revita do `<folder zadań>/inbox/`. Skill zna kroki eksportu z obu programów.
2. Poproś Claude, na przykład: „Przygotuj mój dom do druku w skali 1:200 na K2, ze zdejmowanymi
   kondygnacjami”.
3. Claude zatrzymuje się trzy razy: po planie (skala i poprawki), po podglądach (przygotowane części) oraz,
   gdy powstaną serwery slicera i drukarki, przed startem wydruku.

Trzy pojęcia, których Archi używa w ściśle określonym sensie:

- **płyta druku**: komplet części rozłożony na stole drukarki, czyli jeden plik 3MF do pokrojenia w slicerze
  (nie płyta stropowa);
- **zdejmowana kondygnacja**: część ze swoim stropem i ścianami aż do spodu następnego stropu; po jej zdjęciu
  widać kondygnację niżej jak w rzucie;
- **segment**: kawałek makiety terenu, gdy cała nie mieści się na stole; segmenty skleja się na podkładzie.

### Skala

- Dowolna skala od 1:20 do 1:5000, nie tylko 1:100, 1:200 i 1:500. Ustawienia, których nie podasz, biorą się
  z najbliższej skali bazowej, więc 1:150 działa jak 1:200, a 1:1000 jak 1:500.
- „Jak największa, żeby się zmieściła”: Archi wybiera największą skalę, w której każda część mieści się na
  stole drukarki.
- „Około 30 cm długości”: Archi dobiera skalę do tego wymiaru.
- Każdy plan podaje też najbliższą skalę standardową (1:50, 1:100, 1:200, 1:250, 1:500…).

## Modele terenu (prototyp)

Poproś Claude o model terenu, otoczenia albo mapę działki, adresu lub obszaru w Polsce. Archi pobiera:

- wysokości terenu z numerycznego modelu terenu GUGiK (siatka 1 m);
- budynki z wysokościami ze skaningu laserowego (GUGiK LoD1, obrysy z BDOT10k), a nowsze budynki, których brakuje
  w LoD1, z ewidencji gruntów i budynków (EGiB) lub OpenStreetMap, z wysokością szacowaną z liczby kondygnacji; z `layers: ["surface"]` (domyślnie wyłączone) model pokrycia terenu GUGiK (NMPT), dzięki któremu `export_site_model` odtwarza obiekty charakterystyczne (budynki, których górę model pokrycia terenu stawia ≥10 m nad LoD1, lub od 300 m² o wysokościach dachu różniących się o ≥8 m, o ile nie pasuje do nich dach LoD2, lub wskazane w `landmarks.add`) jako schodkowe bryły albo siatkę powierzchni, z iglicami i otwartą przestrzenią, na warstwie `OBIEKTY_CHARAKTERYSTYCZNE`; tylko eksport CAD; z `layers: ["lanes"]` (domyślnie wyłączone) linie pasów i przejścia dla pieszych z tagów pasów OpenStreetMap (Overpass) w `00-gis/lanes.json`, na warstwach `OZNAKOWANIE_...` w plikach CAD (osobna dla każdego rodzaju oznakowania) i jako cienkie białe linie na mapie od 1:500 (model do druku ich nie ma); pobrane razem z ortofotomapą są odczytane z farby widocznej na zdjęciu (podwójna linia jako dwie) i sprawdzone z mapą zasadniczą powiatu (BDOT500) oraz ze zdjęciami z innych lat, a to, co przy tym odpadło, jest w `lanes.json` z podanym powodem; przejścia dla pieszych, przejazdy dla rowerzystów, linie zatrzymania i ustąpienia pierwszeństwa, strzałki, powierzchnie wyłączone z ruchu (P-21), napisy BUS, STOP, TAXI i DOP, ograniczenia prędkości namalowane na jezdni oraz symbole roweru i osoby niepełnosprawnej są rozpoznawane według rysunków z rozporządzenia o znakach drogowych i rysowane tak, jak są namalowane, pas po pasie i blok po bloku, a przejście, które ma OpenStreetMap tam, gdzie zdjęcie pokazuje gołą nawierzchnię, jest pomijane; ze zdjęcia odczytywane są też miejsca postojowe (rzędy stanowisk, koperty i przerywane krawędzie pasów postojowych, warstwa `OZNAKOWANIE_MIEJSCA_POSTOJOWE`), a stanowiska, które OpenStreetMap ma pojedynczo, są rysowane jako domniemane tam, gdzie zdjęcie nie pokazuje farby; tak samo nawierzchnia pomalowana w całości: czerwona na pasach i przejazdach dla rowerów (`OZNAKOWANIE_DROGI_ROWEROWE`) i niebieska na miejscach dla osób niepełnosprawnych (`OZNAKOWANIE_MIEJSCA_DLA_NIEPELNOSPRAWNYCH`), na własnych warstwach pod białą farbą, a na mapie od 1:500 jako wypełnienie; z `layers: ["orthophoto"]` (domyślnie wyłączone) ortofotomapa GUGiK obszaru: najnowsza o pikselu 10 cm lub mniejszym (w miastach zwykle 5 cm), a gdzie takiej z ostatnich lat nie ma, najnowsza w ogóle, z rokiem zdjęcia, którą `export_site_model` z `texture: true` kładzie na teren i nawierzchnie w OBJ i 3dm (`orthophoto.jpg` obok, nigdy obrazy Google); z opcją `roofs: "lod2"` także kształty dachów z modeli LoD2 GUGiK tam, gdzie istnieją (ok. 63% kraju; pakiet powiatu może mieć ponad 100 MB): eksport CAD buduje je jako zamknięte bryły ze szczytami, model do druku zostaje z płaskimi dachami;
- drogi i ciągi piesze z OpenStreetMap, z szerokościami pomierzonymi w BDOT10k tam, gdzie pasuje jezdnia;
- granicę działki (ULDK) i wszystkie działki wokół z numerami i użytkami (EGiB, GUGiK);
- zieleń w trzech poziomach: wysoką (lasy), średnią (krzewy, żywopłoty) i niską (trawniki, parki) z BDOT10k i
  OpenStreetMap, oraz wody (OpenStreetMap);
- drzewa z modeli 3D drzew GUGiK: położenie, wysokość i koronę każdego drzewa ze skaningu laserowego;
- tereny pod drogami i place z BDOT10k, z których wychodzą chodniki tam, gdzie ewidencja nie podaje użytków;
- plany: miejscowe (MPZP) i plan ogólny, uchwalony albo w opracowaniu (usługi GUGiK), ze strefą działki i jej
  wskaźnikami (wysokość, intensywność, powierzchnia zabudowy, powierzchnia biologicznie czynna), jeśli podaje je
  plan ogólny.

To jedyne narzędzie Archi, które łączy się z internetem, i wysyła tylko modelowany obszar. Z tych danych Archi:

- buduje makietę do druku w skali od 1:100 do 1:5000, stylizowaną jak makieta urbanistyczna z pracowni, żeby
  dobrze się czytała: zieleń podniesiona o 0,4 mm, teren działek na 0, chodniki obniżone o 0,2 mm, jezdnie o
  0,6 mm, z zaokrąglonymi narożnikami skrzyżowań (pas dzielący drogi dwujezdniowej zostaje). Drzewa to kiście
  kul na pniu nie cieńszym niż docelowa ścianka (1,2 mm), więc slicer ich nie gubi, w wysokości ze skaningu i
  bez podpór. Mosty i wiadukty stoją nad drogami i torami, które przekraczają: NMT to sam grunt, więc pomost
  buduje się z OpenStreetMap, na podporach, które stawia Archi (nie na rzeczywistych). Nad tym, co przekracza,
  pomost wznosi się na wysokość skrajni, a nad rzeką, jeziorem lub kanałem na wysokość od poziomu wody (przy jej
  brzegu) rosnącą z szerokością wody; pomost kolejowy jest poziomy z dokładnością do 2 %; w eksporcie CAD pomost
  bierze wysokość z NMPT (numerycznego modelu pokrycia terenu), pobranego wzdłuż mostu, tam gdzie jest wiarygodny; pod każdym końcem pomostu stoi przyczółek (w eksporcie CAD na warstwie `PRZYCZOLKI`), a woda w eksporcie CAD jest płaska i ma ostrą krawędź brzegu; most, którego oba końce leżą poza obszarem, stoi jako płaski pomost
  zastępczy;
- rysuje mapę w skali (jeden PDF na arkusz, nazwany od formatu i skali, np. `site-map-A3-1-1000.pdf`; A4 do A0,
  w druku 100 % zgodna ze skalą; kolejny arkusz nie nadpisuje poprzednich): plan sytuacyjny z działkami i
  numerami, jezdniami z krawężnikami, chodnikami, obiektami mostowymi, budynkami, drzewami (korona i pień),
  zielenią w trzech poziomach (średnia kreskowana) i warstwicami, w grubościach linii jak niżej, oraz strony z
  planami miejscowymi i planem ogólnym w ich kolorach, z legendą i wskaźnikami dla działki. Z `style="diagram"`
  plan sytuacyjny ma styl schematu: jasną, oliwkową mapę koncepcyjną na plansze i prezentacje (stonowane zielenie
  i szarości, pełne korony drzew, budynki obwiedzione ciemnoszarą linią 0,25 mm, pozostałe linie jasnoszare
  0,13 mm, bez cieniowania, warstwic i kreskowania), we własnym pliku (`site-map-A3-1-1000-diagram.pdf`). To mapa
  poglądowa z otwartych danych, nie mapa do celów projektowych;
- eksportuje teren w rzeczywistej wielkości, w metrach, do Revita, Archicada, Blendera i FreeCAD-a (`site.ifc`,
  `site.dxf`, `site-plan.dxf`, `site.obj`, `terrain-points.csv`). To model do projektowania, więc nic w nim nie
  jest stylizowane: rzeczywiste wysokości, bez podniesionej zieleni i obniżonych ulic, drzewa w wymiarach ze
  skaningu (korona ze skaningu, pień szacowany). Jezdnie, chodniki i zieleń są osobnymi powierzchniami
  wyciętymi dokładnie po obrysie, nie w schodkach siatki terenu, a prosta krawędź jest jedną prostą linią;
  budynki to wyciągnięcia obrysów. Mosty mają swoje elementy jako bryły na osobnych warstwach: pomost, chodniki,
  balustrady, filary, przyczółki oraz, zależnie od typu, pylony, wanty, łuki lub kratownice (belkowy, łukowy,
  kratownicowy, podwieszony, wiszący). Otwarte dane nie podają konstrukcji mostu, więc każdy zaczyna jako belka ze
  zwykłymi chodnikami i balustradami, z oznaczonymi domysłami, a parametry są w `00-gis/bridges.json`: popraw je tam
  (typ, położenie i wysokość pylonów) po obejrzeniu ortofotomapy lub zdjęć, a następny eksport ich użyje; nowe
  pobranie zachowuje plik. Model do druku zostaje przy prostym pomoście i mówi, których pylonów i want nie
  zawiera. Archi nie korzysta z obrazów Google, a Claude nie pobiera ich ani nie analizuje dla Archi. Początek układu jest w środku obszaru, w EPSG:2180, z rzeczywistymi
  wysokościami. Żeby pliki pasowały do Twojego modelu, podaj jego układ (EPSG:2180 albo PUWG 2000, strefy 5-8,
  czyli EPSG:2176-2179), jego punkt bazowy, rzędną jego zera i jego ramkę jako obrys przycięcia (może być
  obrócona względem obszaru): każdy wierzchołek jest przeliczany do tego układu, a wszystko przycięte po ramce.
  Układ, punkt bazowy i rzędna zera są zapisane w IFC i w `README.txt`. Każdy rodzaj elementu jest na osobnej warstwie, o tej samej nazwie we
  wszystkich plikach: warstwy prezentacji w IFC (Archicad wczytuje je jako swoje warstwy), warstwy DXF, grupy
  OBJ. Revit nie czyta warstw IFC, tylko sortuje według klas IFC, a ObjectType każdego elementu (`Carriageway`,
  `Sidewalk`, `Lawns`, `Tree`, `ExistingOnPlot`, …) rozróżnia je w filtrach. Zapisywane są tylko warstwy, na
  których coś jest. Warstwy i grubości linii na planie sytuacyjnym 2D (`site-plan.dxf`):

  | Grupa | Warstwy | Grubość |
  |---|---|---|
  | Teren | `TEREN`; warstwice `WARSTWICE_GLOWNE` (0,18), `WARSTWICE`; rzędne w narożnikach działki i w siatce na niej `RZEDNE`; skarpy i budowle ziemne z BDOT10k `SKARPY` | 0,13 mm |
  | Komunikacja | jezdnie `JEZDNIE` (krawędzie na `KRAWEZNIKI`, 0,25); tory `TORY` (0,35); obiekty mostowe `MOSTY` (0,25); ścieżki gruntowe `SCIEZKI` (przerywane, 0,13) | |
  | Nawierzchnie | `CHODNIKI` (krawędzie na `KRAWEDZIE_CHODNIKOW`, 0,18); place i strefy piesze `PLACE` (0,18); ciągi piesze poza ulicą `CIAGI_PIESZE`; drogi rowerowe `DROGI_ROWEROWE`; parkingi `PARKINGI` | 0,13 mm |
  | Zieleń | drzewa `ZIELEN_WYSOKA` (0,18); lasy `LASY` (0,18); krzewy, kreskowane, `ZIELEN_SREDNIA`; trawniki `ZIELEN_NISKA`; boiska i place zabaw `TERENY_REKREACYJNE` | 0,13 mm |
  | Woda | `WODY` (0,18); cieki i rowy `CIEKI` | 0,13 mm |
  | Budynki | `BUDYNKI`; budynki na działce `BUDYNKI_NA_DZIALCE` | 0,35 mm |
  | Granice | działka projektowana `DZIALKA_PROJEKTOWANA` (0,50); działki `DZIALKI`; numery `NUMERY_DZIALEK`; granica pobranego obszaru `OBSZAR_OPRACOWANIA` (przerywana) | 0,13 mm |

  Nazwy warstw idą za ustawieniem języka (po angielsku `PLOT`, `BUILDINGS`, `SIDEWALKS`, …). Parkingi to tylko
  te, które rysuje BDOT10k (większe); skarpy są z BDOT10k w skali 1:10 000. Ciągi piesze, drogi rowerowe i place
  pochodzą z klas ścieżek OpenStreetMap; obszarami są tylko utwardzone. Instrukcja otwierania plików jest
  w `README.txt` obok nich. Pliki DXF zapisuje Archi
  (format AutoCAD 2000); sprawdzone w LibreOffice i Blenderze, jeszcze nie w Archicadzie, Revicie ani AutoCAD-zie.

Dane dróg © autorzy OpenStreetMap (ODbL); kafle OpenFreeMap, © OpenMapTiles. Modele drzew © GUGiK (CC BY 4.0).

## Samouczek

Wklejaj te polecenia do Claude po kolei, w jednej rozmowie, żeby zobaczyć każdą część Archi w działaniu. Część 1
potrzebuje tylko internetu, część 2 Twojego własnego eksportu IFC. Wyniki poniżej to stan otwartych danych z
grudnia 2026 r.; zmieniają się, gdy GUGiK i OpenStreetMap je aktualizują.

### Część 1: teren w Polsce

**1. Pobierz teren.**

```text
Pobierz dane terenu dla adresu Warszawa, Mokotowska 50, obszar 200 × 200 m wokół.
```

Claude mówi, że lokalizacja trafia do GUGiK i OpenFreeMap, a po około 40 s podaje: działkę 173, teren
108–115 m n.p.m., 49 budynków, 68 działek, 62 drzewa, tabelę wielkości makiety w różnych skalach i planowanie:
projekt planu ogólnego obejmuje działkę strefą 3959SW. Ostrzeżenie mówi, że Warszawa nie publikuje użytków, więc
pas drogowy pochodzi z terenów pod drogami z BDOT10k.

**2. Zapytaj, na co pozwalają plany.**

```text
Na co pozwalają plany na tej działce? Podaj strefę, jej wskaźniki i czy już obowiązuje.
```

Odpowiedź pochodzi z pobranych danych: strefa wielofunkcyjna z zabudową mieszkaniową wielorodzinną, wysokość
do 25 m, intensywność nadziemna do 5, udział powierzchni zabudowy do 100 %, udział powierzchni biologicznie
czynnej co najmniej 30 %. To projekt, więc sam nikogo nie wiąże, dopóki miasto go nie uchwali.

Claude mówi też, co to znaczy w praktyce. Dopóki w gminie nie obowiązuje plan ogólny, decyzję o warunkach
zabudowy co do zasady wyda się tylko na wniosek złożony przed 1 września 2026 r., a nowego planu miejscowego się
nie uchwali. Przy 100 % zabudowy te 30 % trzeba zapewnić na zielonych dachach i tarasach, a te liczą się w
połowie, więc muszą zająć co najmniej 60 % powierzchni działki.

**3. Narysuj mapę.**

```text
Narysuj mapę na arkuszu A3 z numerami działek i planami, i pokaż mi strony.
```

W około 2 s `make_site_map` zapisuje w folderze zadania `map/site-map-A3-1-1000.pdf`: plan sytuacyjny i
stronę z projektem planu ogólnego. Wydrukowana w 100 % jest zgodna ze skalą.

**4. Zmień arkusz.**

```text
Narysuj jeszcze raz tylko plan sytuacyjny w skali 1:500 na A2.
```

Trafia do `site-map-A2-1-500.pdf`, obok arkusza A3.

**5. Zbuduj makietę.**

```text
Zbuduj makietę do druku w skali 1:1000 z terenem warstwicowym, pokaż podgląd aksonometryczny i z góry, i sprawdź, czy da się ją wydrukować.
```

Jeden segment, gotowy w kilka sekund. Claude ogląda podglądy i podaje wynik kontroli dla każdej części.

**6. Zobacz poziomy jak w makiecie z pracowni.** Marki publikują użytki, więc widać działki drogowe:

```text
Teraz pobierz działkę 143402_1.0056.6 w Markach, zbuduj ją w 1:1000 z terenem warstwicowym i pokaż podgląd z góry.
```

`143402_1.0056.6` to identyfikator działki ewidencyjnej, ten sam co w wypisie z rejestru gruntów i na Geoportalu:
jednostka ewidencyjna 143402_1 (Marki), obręb 0056, działka 6. Sam numer nie wystarczy, bo działka 6 jest w wielu
obrębach; zamiast identyfikatora można podać adres.

Zieleń stoi 0,4 mm wyżej, chodniki są obniżone o 0,2 mm, a jezdnie o 0,6 mm; drzewa stoją jako kiście kul.
Makieta ma dwa segmenty. Pobranie znajduje też plan
miejscowy z 1997 r. i strefę 41SJ projektu planu ogólnego. Dla porównania z samymi jezdniami:

```text
Zbuduj ją jeszcze raz z samymi jezdniami i pokaż znowu podgląd z góry.
```

**7. Przenieś teren do Archicada albo Revita.**

```text
Wyeksportuj ten teren do Archicada.
```

`export_site_model` zapisuje `cad/site.ifc`, `site.dxf`, `site-plan.dxf`, `site.obj` i `terrain-points.csv` (oraz `site.3dm` dla Rhino, gdy o niego poprosisz w `formats`: warstwy, budynki jako zamknięte wyciągnięcia z dziedzińcami, właściwości użytkownika; budynki o szacowanej wysokości na warstwie `BUDYNKI_WYSOKOSC_SZACOWANA`) w
rzeczywistej wielkości, w metrach, bez stylizacji makiety do druku, każdy rodzaj elementu na osobnej warstwie
(te same nazwy we wszystkich plikach). `site-plan.dxf` to plan 2D w grubościach linii z tabeli wyżej. `README.txt` obok nich podaje przesunięcie początku układu.
Dla obszaru pobranego jako siatka zadań podaj je wszystkie, a `export_site_model` połączy je w jeden model w nowym zadaniu (`job_ids`): każdy budynek, drzewo i działka raz, drogi i pokrycie terenu scalone, most przez styk jako jedno przęsło.
Jeśli Twój model ma własne współrzędne, powiedz to, a pliki do niego pasują:

```text
Wyeksportuj w PUWG 2000 strefa 7 z naszym punktem bazowym 7500450, 5788700, zero na 79,33 m, przycięte do tej ramki: ...
```

**8. Rozłóż do druku.**

```text
Rozłóż makietę na stole drukarki do druku.
```

Claude najpierw prosi o zgodę. Potem `export_job` zapisuje jeden plik 3MF na płytę druku w `02-prep/`; otwórz je
w Creality Print, żeby pokroić i wydrukować.

### Część 2: Twój budynek

Wyeksportuj IFC z Archicada albo Revita do `<folder zadań>/inbox/`. Jeśli nie wiesz jak:

```text
Jak wyeksportować model z Archicada do IFC dla Archi?
```

**1. Sprawdź model.**

```text
Sprawdź najnowszy model w moim inboxie.
```

Claude podaje kondygnacje, wymiary w metrach i liczbę elementów według klas IFC.

**2. Zaplanuj wydruk.**

```text
Zaplanuj wydruk tak duży, jak się zmieści na mojej drukarce, ze zdejmowanymi kondygnacjami.
```

`plan_print` wybiera największą skalę, w której każda część mieści się na stole, i wymienia elementy za cienkie
do druku z poprawką, za wąskie otwory oraz liczbę płyt druku. Tu Claude czeka na Twoją zgodę.

**3. Zatwierdź i przygotuj.**

```text
Weź najbliższą skalę standardową i działaj.
```

`prepare_model` buduje części; Claude je sprawdza, pokazuje widok aksonometryczny, z góry, przekrój i widok
rozstrzelony, i znowu czeka.

**4. Przyjrzyj się.**

```text
Pokaż mi rzuty i miejsca, gdzie ściany są za cienkie.
```

Rzuty to przekroje poziome w połowie wysokości każdej części, opisane poziomem cięcia w metrach, w tym samym
układzie co poziomy kondygnacji w modelu.

**5. Wyeksportuj płyty druku.**

```text
Zatwierdzam. Wyeksportuj płyty druku.
```

`export_job` zapisuje pliki płyt druku w `02-prep/`.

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
