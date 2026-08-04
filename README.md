# Análise Exploratória de Dados: Diagnóstico de Churn e Impacto Financeiro

Este projeto apresenta uma Análise Exploratória de Dados (EDA) acompanhada de uma aplicação de um modelo de machine learning não supervisionado focadas em entender o churn de clientes. O objetivo central foi identificar os gatilhos que levam à saída de clientes e medir o impacto financeiro real dessas perdas para a organização.

🚀 Linha de Raciocínio

A construção do código e da análise seguiu um fluxo lógico de cinco etapas:

1) Estatística Descritiva: Levantamento de médias e dispersão para entender a natureza dos dados.

2) Tratamento de Dados: Higienização da base e preenchimento de nulos (uso estratégico da mediana devido à assimetria).

3) Perfil Financeiro: Identificação do "peso" de cada variável no faturamento através de análises bivariadas e multivariadas.

4) Impacto do Churn: Validação cruzada entre a frequência de saídas e o valor financeiro perdido.

5) Aprofundamento da Análise: Aplicação de um modelo de machine learning não supervisionado, a Análise de Correspondência Múltipla (ACM), para aprofundar a análise de correlação entre as principais variáveis categóricas.

🔍 Desenvolvimento e Insights
1. Estatística Descritiva e Comportamento dos Dados

    A análise inicial revelou um Desvio-Padrão ($2266.77) muito próximo da Média ($2283.30), indicando uma dispersão de quase 100%, confirmando que os dados de receita são altamente dispersos.
    
    A diferença considerável entre a média e a mediana ($1397.47) revelou a influência de outliers (clientes com receitas muito acima do padrão), o que direcionou as decisões de tratamento subsequentes.

![Distribuição da receita total evidenciando a presença de outliers e a dispersão dos dados](img/dispersao_rt.png)

![Distribuição da receita total evidenciando a presença de outliers e a dispersão dos dados](img/dispersao_rm.png)

2. Tratamento de Dados

    Devido à assimetria identificada, optou-se pela mediana para preencher valores nulos na coluna de receita total, evitando que os outliers distorcessem a base de dados.

    Categorização de dados faltantes em variáveis qualitativas para garantir que nenhum registro relevante fosse descartado.

    Também foi constatado que o churn está crescente entre os meses de abril e maio.

![Análise temporal da taxa de churn](img/analise_temporal.png)

3. Análise do Perfil Financeiro

    Análise Bivariada: Antes de olhar para o Churn, entendemos como a receita se distribui. Os boxplots revelaram que o faturamento é sensível ao tipo de contrato e ao tamanho da empresa.

    O churn se concentra em clientes de menor receita total, mas de maior Receita Mensal. Isso indica que o problema não é o preço do serviço em si, mas sim a retenção precoce. Clientes que pagam mensalidades altas, mas saem rápido, geram uma receita total baixa.

![Relação entre as variáveis para compreensão inicial do impacto financeiro de cada](img/relacao_variaveis.png)

4. Diagnóstico de Churn: Frequência e Valor

    Análise Multivariada: Explorei as combinações entre as principais variáveis categóricas (tipo de contrato, classificação de funcionários, tipo de empresa e tipo de pagamento) com status de Churn para entender o impacto financeiro no negócio a relação entre tais variáveis para entender o "peso" de cada uma no negócio.

    Ao isolar apenas os clientes com status de Churn, comparei se o volume de cancelamentos acompanhava o prejuízo financeiro. Foi identificado que perfis de pagamento único (boleto) e contratos curtos são os principais detratores.

![Relação entre as variáveis para compreender o impacto financeiro junto do churn](img/relacao_variaveis_churn.png)

5. Análise de Correspondência Múltipla (ACM)

    Capacidade Explicativa do Modelo: O Mapa Perceptual sintetiza as associações entre as variáveis categóricas do estudo por meio de duas dimensões principais, que juntas explicam 48,61% da inércia total do conjunto de dados (31,06% na Dimensão 1 e 17,55% na Dimensão 2).

    Análise dos Eixos:

        Lado Esquerdo (Valores Negativos): Concentra empresas de perfil menor e maior volatilidade (Churn__Sim, Contrato__Mês-a-mês, Possui mais de um sócio__Não e Funcionários__até 5 funcionários).

        Lado Direito (Valores Positivos): Concentra empresas com maior estrutura e estabilidade contratual (Contrato__Anual, Possui mais de um sócio__Sim e Funcionários__6 ou mais funcionários).

        Eixo Vertical: Separa principalmente a categoria atípica Contrato__Trimestral das demais modalidades de contrato.

    Principais Associações e Perfis Identificados: Clientes individuais ou de microempresas sem contrato de fidelidade apresentam a maior proximidade espacial com a perda de clientes. Por outro lado, empresas estruturadas (com sócios e mais de 6 funcionários) associam-se a contratos anuais e à retenção contínua dos serviços.

![Apresentação do mapa perceptual elaborado a partir da ACM](img/mapa_perceptual.png)

💡 Conclusão Final

A análise demonstrou que o Churn está concentrado em empresas de diferentes tipos (pequena ou micro) com contrato mês a mês e forma de pagamento via boleto único. Apesar do tipo de pagamento se destacar, a forma de contrato mês a mês se destaca pela frequência de cancelamentos e também pelo impacto financeiro derivado destes cancelamentos.

Embora o boleto seja um ponto crítico, o modelo de contrato mensal é o fator determinante: ele apresenta tanto a maior frequência de saídas quanto o maior impacto financeiro. Isso sugere que a facilidade de cancelamento (baixa barreira de saída) aliada a um perfil de pagamento manual gera uma instabilidade severa no fluxo de caixa.

🛠️ Sugestões de Negócio

Baseado nos insights extraídos, propõe-se:

1) Incentivo à Recorrência: Oferecer benefícios ou descontos para a migração do plano Mensal para o Trimestral ou Anual, aumentando o lock-in do cliente.

2) Fidelização no Pagamento: Implementar campanhas para substituir o Boleto Único por formas de pagamento automático (cartão ou débito), reduzindo o churn involuntário.

3) Acompanhamento Preditivo: Criar um fluxo de Customer Success específico para microempresas nos primeiros 60 dias, período identificado como de maior risco.

Script desenvolvido em Python com as bibliotecas Pandas, Numpy, Matplotlib, Seaborn e Prince.