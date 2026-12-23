# Regras de Revisão Automática — paraguay-io

Ao revisar qualquer Pull Request neste repositório, verifique prioritariamente:

## 1. Dados Geoespaciais (`scripts/`, `public/data/`)
- **CRS correto:** cálculos métricos (área, distância, buffer, centralidade) devem usar projeção métrica (`EPSG:32721` para Assunção/Paraguai), nunca graus (`EPSG:4326`).
- **GeoJSON para o mapa:** arquivos em `public/data/*.geojson` devem estar em `EPSG:4326` com ordem `[longitude, latitude]` (para Assunção: lon entre `-58` e `-57`, lat entre `-26` e `-25`).
- **Integridade:** sinalize qualquer risco de `NaN`, `Infinity`, geometrias inválidas ou arquivos GeoJSON acima de 10 MB sem simplificação/tiling.
- **Rastreabilidade:** novas camadas de dados devem registrar fonte e data de captura em metadados.

## 2. Frontend e MapLibre (`src/`, `app/`)
- Verifique se camadas e event listeners do MapLibre são limpos corretamente no cleanup de efeitos React.
- Sinalize carregamento síncrono ou re-renderizações desnecessárias que travem o mapa ao alternar camadas.
- Garanta que não haja URLs quebradas para arquivos em `public/data/`.

## 3. Segurança e Higiene
- Bloqueie qualquer chave de API, token ou credencial hardcoded.
- Não aprove PRs que silenciosamente removam testes ou checagens de tipo para fazer o build passar.
