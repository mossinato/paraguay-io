# Como ligar o loop automático no Cursor (`paraguay-io`)

Depois de copiar `.cursor/` para a raiz do repositório `mossinato/paraguay-io` e dar push para a `main`, configure as Automations em `https://cursor.com/automations` (ou rodando `/automate` no chat do Cursor):

## Labels recomendadas no GitHub
Crie estas labels no repositório `mossinato/paraguay-io`:
- `ready:data-science`
- `ready:engineering`
- `blocked:data`
- `ready:qa`
- `needs:adversarial-review`
- `changes:requested`
- `qa:passed`
- `review:passed`
- `needs:human`

## As 5 Automations do Loop

| # | Papel | Gatilho no GitHub | Modelo sugerido | Instrução da Automation |
|---|---|---|---|---|
| 1 | **Produto** | Issue criada com label `idea` (ou manual) | Modelo forte de raciocínio | "Use o subagente `product-manager` para quebrar esta ideia em specs e Issues atômicas com labels `ready:data-science` ou `ready:engineering`." |
| 2 | **Cientista de Dados** | Issue recebe label `ready:data-science` | Modelo A (ex.: Claude) | "Use o subagente `data-scientist` para resolver esta Issue, validar os dados e abrir o PR com labels `ready:qa` e `needs:adversarial-review`." |
| 3 | **Engenheiro** | Issue recebe label `ready:engineering` (ou PR recebe `changes:requested`) | Modelo A (ex.: Claude) | "Use o subagente `software-engineer` para implementar esta Issue (ou corrigir os itens `Blocker`/`Major` do PR), validar o build e marcar `ready:qa` + `needs:adversarial-review`." |
| 4 | **QA** | PR aberto/atualizado com label `ready:qa` | Modelo rápido com foco em execução | "Use o subagente `qa-engineer` para validar critérios de aceite, GeoJSON e navegador, comentando `QA: PASS` ou `QA: FAIL`." |
| 5 | **Revisor Confrontante** | PR aberto/atualizado com label `needs:adversarial-review` | **Modelo B diferente do Modelo A** (ex.: GPT / Composer / Grok) | "Use o subagente `adversarial-reviewer` para auditar o diff de forma crítica (somente leitura) e postar `APPROVE` ou `REQUEST_CHANGES`." |

## Revisão complementar (nativa)
- Ative o **Bugbot** no repositório (ele lerá `.cursor/BUGBOT.md` automaticamente em todo PR).
- Mantenha o **merge na `main` manual** (ou via Branch Protection exigindo `qa:passed` + `review:passed` + sua aprovação) até o fluxo rodar redondo.

## Travas de custo e segurança
1. **Máximo de 3 rodadas por PR:** todos os agentes param e aplicam `needs:human` se o PR não convergir em 3 iterações.
2. **Sem auto-merge na `main` no início:** o loop prepara, testa e revisa tudo sozinho; você só revisa o resumo final e clica em Merge.
3. **Modelos realmente diferentes:** só troque o campo `model:` em `.cursor/agents/adversarial-reviewer.md` (ou na Automation #5) para um ID de modelo distinto do usado pelo Engenheiro/Cientista.
