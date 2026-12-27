# Como contribuir

Projeto independente de pesquisa, aberto e sem fins lucrativos. Correções, críticas ao método,
reproduções dos resultados e novos experimentos são bem-vindos.
Issues and pull requests in English are welcome too.

## Por onde começar

- **Achou um erro ou um número que não bate?** Abra uma issue com o comando que
  rodou, o que esperava e o que obteve.
- **Reproduziu os resultados?** Conte numa issue, mesmo (ou principalmente) se
  deram diferente. Informe hardware e versão do PyTorch.
- **Quer mexer no código?** As [limitações conhecidas](README.md#limitações-conhecidas)
  são os problemas em aberto mais úteis.

## Antes do pull request

```bash
ruff check src tests scripts
pytest
```

Se mexeu no site, em `site/dashboard`: `npm run test:server` e `npm run build`.

## Regras do projeto

1. **Todo número tem procedência.** Resultado novo vem com o comando que o
   reproduz e entra em [`docs/results.md`](docs/results.md).
2. **O conjunto de teste não serve para escolher modelo.** Decisões usam validação.
3. **Resultado negativo também se publica.**
4. **Dados e pesos não entram no git.** As imagens seguem os termos de cada fonte.
5. **Mudou o contrato da API?** Suba `CONTRACT_VERSION` e atualize
   [`docs/api.md`](docs/api.md).
