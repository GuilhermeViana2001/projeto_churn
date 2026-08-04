# %% Importando as bibliotecas

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import prince

# %% Importando o arquivo

df_churn = pd.read_csv('data/customer_churn_with_months.csv')
df_churn.head()

# %% Explorando os tipos das variáveis

df_churn.info()

# %% Transformando variáveis equivocadamente entendidas como inteiras

df_churn['Fundação da empresa'] = df_churn['Fundação da empresa'].astype('object')
df_churn['Emite boletos'] = df_churn['Emite boletos'].astype('object')

# %% Removendo a coluna ID para não atrapalhar na análise

df_churn = df_churn.drop(columns=['ID'])

# %%% Criando um DF com visualização da análise exploratória

eda = pd.DataFrame({
    'Valores Nulos': df_churn.isna().sum(),
    'Valores Duplicados': df_churn.duplicated().sum(),
    'Tipos dos Dados': df_churn.dtypes,
    'Valores Únicos': df_churn.nunique()
})

eda

# Chama a atenção a alta quantidade de valores nulos em mês churn.
# Isso se deve aos meses em que não houve churn. Logo, o cliene segue.

# %% Substituindo os nulos em 'mes_churn' por 'Ativo'

df_churn['mes_churn'] = df_churn['mes_churn'].fillna('Ativo')

# %% Substituindo os nulos em 'Possui Contador' por 'Não Informado'

df_churn['PossuiContador'] = df_churn['PossuiContador'].fillna('Não informado')

# %% Breve análise descritiva das variáveis quantitativas

df_churn.describe()

# %% Análise descritiva dos valores da coluna 'Receita total'

print(f'Média: {df_churn['Receita total'].mean():.2f}')
print(f'Mediana: {df_churn['Receita total'].median():.2f}')
print(f'Desvio-Padrão: {df_churn['Receita total'].std():.2f}')

# A média e o desvio-padrão possuem valores muito próximos, o que indica uma
# grande variação entre os valores. Além disso, a diferença da média para a
# mediana é considerável, o que reforça a conclusão anterior e indica uma
# possível influência de outliers. Sendo assim, vou optar pela mediana para
# substituir os valores nulos da coluna 'Receita total'.

# %% Visualização da dispersão entre os dados da coluna 'Receita total'

plt.figure(figsize=(10, 5))
sns.histplot(df_churn['Receita total'], kde=True)
plt.axvline(df_churn['Receita total'].mean(), color='red', linestyle='--',
            label=f"Média: {df_churn['Receita total'].mean():.2f}")
plt.axvline(df_churn['Receita total'].median(), color='green', linestyle='-',
            label=f"Mediana: {df_churn['Receita total'].median():.2f}")
plt.legend()
plt.show()

# %% Substituindo os valores nulos da coluna 'Receita total' pela sua mediana

mediana_receita_total = df_churn['Receita total'].median()
df_churn['Receita total'] = df_churn['Receita total'].fillna(mediana_receita_total)

# %% Confirmando que não restaram nulos

df_churn.isna().sum()

# %% Análise de outliers na coluna 'Receita Total'

sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 4))
sns.boxplot(x=df_churn['Receita total'], color='skyblue')
plt.title('Distribuição de Receita Total')
plt.xlabel('Receita total (R$)')
plt.show()

# Indica que boa parte da Receita Total está concentrada em valores entre R$ 500 (1Q)
# e R$ 3800 (3Q). No entanto, a grande dstribuição dos dados faz com que o limite
# superior esteja acima de R$ 8000.

# %% Análise de outliers na coluna 'Receita Mensal'

sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 4))
sns.boxplot(x=df_churn['Receita mensal'], color='skyblue')
plt.title('Distribuição de Receita Mensal')
plt.xlabel('Receita mensal (R$)')
plt.show()

# Indica a concentração da maior parte das mensalidades entre R$ 35 (1Q) e
# R$ 90 (3Q). Aqui os dados apresentam um nível de dispersão menor, visto que
# o limite inferior está em R$ 15 (aproximadamente) e o superioe está quase 
# em R$ 120.

# %% Análise temporal dos índices de churn

df_saidas = df_churn[df_churn['mes_churn'] != 'Ativo']

churn = df_saidas.groupby('mes_churn').size().reset_index(name='Quantidade')
churn = churn.sort_values('mes_churn')

plt.figure(figsize=(10, 5))
sns.lineplot(data=churn,
             x='mes_churn',
             y='Quantidade',
             marker='o',
             markersize=10,
             color='darkred',
             linewidth=3)

plt.title('Evolução Mensal do Churn', fontsize=14)
plt.ylabel('Quantidade de Cancelamentos')
plt.xlabel('Mês do Churn')
plt.show()

# A taxa de churn está crescente e constante

# %% Comparativo Churn vs Receita Total

plt.figure(figsize=(8, 6))
sns.boxplot(x='Churn', y='Receita total',
            data=df_churn, palette='Set2')
plt.title('Análise de Receita Total vs Churn')
plt.show()

# A concentração do Churn está nos clientes de menor receita total.
# Onde está o problema que está causando o Churn?
# Vamos conferir a relação com a receita mensal.

# %% Comparativo Churn vs Receita Mensal

plt.figure(figsize=(8, 6))
sns.boxplot(x='Churn', y='Receita mensal',
            data=df_churn, palette='Set2')
plt.title('Análise de Receita Mensal vs Churn')
plt.show()

# Aqui chama a atenção que a concentração do Churn está, justamente,
# nos clientes com receita mensal mais alta. Ainda não dá para saber
# com precisão a influência do financeiro no Churn.

# %% Comparativo Funcionários vs Receita Total

plt.figure(figsize=(8, 6))
sns.boxplot(x='Funcionários', y='Receita total',
            data=df_churn, palette='Set2')
plt.title('Comparativo Funcionários vs Receita Total')
plt.show()

# Níveis de receita total semelhantes entre as duas categorias. Empresas com até
# 5 funcionários beiram os R$ 4000. Enquanto empresas com 6 ou mais funcionários
# estão um pouco acima dos R$ 4000.

# %% Comparativo Funcionários vs Receita Mensal

plt.figure(figsize=(8, 6))
sns.boxplot(x='Funcionários', y='Receita mensal',
            data=df_churn, palette='Set2')
plt.title('Comparativo Funcionários vs Receita Mensal')
plt.show()

# Empresas com até 5 funcionários são responsáveis por um número maior de receita
# mensal, concentrando-se entre R$ 45 e R$ 90 e com mediana mais próxima de R$ 80.
# Enquanto clientes com 6 ou mais funcionários possuem uma receita mensal com o
# espaço entre 1Q e 3Q mais distribuído entre R$ 25 e R$ 85, além de uma mediana
# menor, que está um pouco acima de R$ 60.

# %% Analisando a quantidade de clientes em cada classificação de funcionários

df_churn['Funcionários'].value_counts()

# Seria possível concluir que, se ambos possuem uma receita total similar, porém,
# com a receita mensal das empresas com até 5 funcionários maior, possivelmente
# indicaria que temos mais clientes com até 5 funcionários. E isso se confirma.
# São 4933 clientes com até 5 funcionários e 2110 com 6 ou mais funcionários.

# %% Comparativo Contrato vs Receita Total

plt.figure(figsize=(8, 6))
sns.boxplot(x='Contrato', y='Receita total',
            data=df_churn, palette='Set2')
plt.title('Comparativo Contrato vs Receita Total')
plt.show()

# %% Comparativo Contrato vs Receita Mensal

plt.figure(figsize=(8, 6))
sns.boxplot(x='Contrato', y='Receita mensal',
            data=df_churn, palette='Set2')
plt.title('Comparativo Contrato vs Receita Mensal')
plt.show()

# Enquanto a Receita Total é bem dividida em relação aos tipos de contrato, em
# que mês a mês possui a maioria abaixo dos R$ 2000, trimestral com a maioria
# numa faixa entre R$ 1000 e R$ 5000 e anual com R$ 1500 até R$ 6000, a Mensal
# com os três tipos tendo a maioria não passando a faixa entre R$ 80 e 100 e
# partindo de cerca de R$ 50 para mês a mês e de R$ 30 para trimestral e anual.

# %% Comparativo Tipo de empresa vs Receita Total

plt.figure(figsize=(8, 6))
sns.boxplot(x='Tipo de empresa', y='Receita total',
            data=df_churn, palette='Set2')
plt.title('Comparativo Tipo de empresa vs Receita Total')
plt.show()

# %% Comparativo Tipo de empresa vs Receita Mensal

plt.figure(figsize=(8, 6))
sns.boxplot(x='Tipo de empresa', y='Receita mensal',
            data=df_churn, palette='Set2')
plt.title('Comparativo Tipo de empresa vs Receita Mensal')
plt.show()

# Tanto a receita total quanto mensal são muito similares, seja em 
# micro empresa ou pequena empresa. Não há diferenças significativas.

# %% Comparativo Tipo de pagamento vs Receita Total

plt.figure(figsize=(8, 6))
sns.boxplot(x='Tipo de pagamento', y='Receita total',
            data=df_churn, palette='Set2')
plt.title('Comparativo Tipo de pagamento vs Receita Total')
plt.xticks(rotation=45)
plt.show()

# %% Comparativo Tipo de pagamento vs Receita Mensal

plt.figure(figsize=(8, 6))
sns.boxplot(x='Tipo de pagamento', y='Receita mensal',
            data=df_churn, palette='Set2')
plt.title('Comparativo Tipo de empresa vs Receita Mensal')
plt.xticks(rotation=45)
plt.show()

# %% Entendendo a relação entre todas as variáveis analisadas

relacao = sns.catplot(
    data=df_churn,
    kind='count',              # Define que o objetivo é contagem
    x='Contrato',              # Eixo X
    hue='Funcionários',        # Barras alinhadas lado a lado
    col='Tipo de empresa',     # Divide em colunas de gráficos
    row='Tipo de pagamento',   # Divide em linhas de gráficos
    palette=['darkred', 'green'],
    height=4,                  # Altura de cada quadrante
    aspect=1.2                 # Proporção de largura
)

relacao.set_axis_labels("Tipo de Contrato", "Contagem")
relacao.set_titles("{col_name} | {row_name}")
relacao.fig.suptitle('Relação entre Contrato, Funcionários, Empresa e Pagamento', y=1.05, fontsize=16)

plt.show()

# %% Comparativo Contrato e Funcionários vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato', 
    y='Receita total', 
    hue='Funcionários',       
    estimator=sum, 
    palette=['darkred', 'green'],
)

plt.show()

# Grande concentração de perda financeira por conta do Churn nas empresas
# com até 5 funcionários e tipo de contrato mês a mês.

# %% Contagem de Frequência de Churn em Contrato e Funcionários

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato',
    hue='Funcionários',
    palette=['darkred', 'green']
)
plt.title('Quantidade de Cancelamentos (Frequência)')

# %% Comparativo Contrato e Tipo de empresa vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato', 
    y='Receita total', 
    hue='Tipo de empresa',       
    estimator=sum, 
    palette=['darkred', 'green'],
)

plt.show()

# Impacto financeiro mais forte nos contratos mês a mês, independente de ser
# pequena ou micro empresa.

# %% Contagem de Frequência de Churn em Contrato e Tipo de empresa

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato',
    hue='Tipo de empresa',
    palette=['darkred', 'green']
)

plt.title('Quantidade de Cancelamentos (Frequência)')

# O churn é muito frequente nos contratos mês a mês, independente de ser pequena ou micro empresa.

# %% Comparativo Contrato e Tipo de pagamento vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato', 
    y='Receita total', 
    hue='Tipo de pagamento',       
    estimator=sum, 
    palette=['darkred', 'green', 'blue', 'orange'],
)

plt.show()

# Boleto de pagamento único em contrato mês a mês é disparada a forma de 
# pagamento com maior impacto financeiro nos clientes com churn.

# %% Contagem de Frequência de Churn em Contrato e Tipo de pagamento

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Contrato',
    hue='Tipo de pagamento',
    palette=['darkred', 'green', 'blue', 'orange']
)

plt.title('Quantidade de Cancelamentos (Frequência)')

# A frequência acompanha o impacto financeiro. Boleto de pagamento único em
# contrato mês a mês é a que possui maior impacto de churn.

# %% Comparativo Funcionários e Tipo de pagamento vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Funcionários', 
    y='Receita total', 
    hue='Tipo de pagamento',       
    estimator=sum, 
    palette=['darkred', 'green', 'blue', 'orange'],
)

plt.show()

# %% Contagem de Frequência de Churn em Funcionários e Tipo de pagamento

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Funcionários',
    hue='Tipo de pagamento',
    palette=['darkred', 'green', 'blue', 'orange']
)

plt.title('Quantidade de Cancelamentos (Frequência)')

# Tanto no impacto financeiro quanto na contagem, empresas com até 5 funcionários
# e, novamente, boleto de pagamento único em contrato mês a mês, são as que 
# apresentam os maiores índices de churn.

# %% Comparativo Funcionários e Tipo de empresa vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Funcionários', 
    y='Receita total', 
    hue='Tipo de empresa',       
    estimator=sum, 
    palette=['darkred', 'green'],
)

plt.show()

# %% Contagem de Frequência de Churn em Funcionários e Tipo de empresa

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Funcionários',
    hue='Tipo de empresa',
    palette=['darkred', 'green']
)

plt.title('Quantidade de Cancelamentos (Frequência)')

# Tanto no impacto financeiro quanto no índice de churn, seja em pequenas ou
# micro empresas, são empresas com até 5 funcionários. Aqui o tipo de empresa
# não é um fator determinante para definir o churn.

# %% Comparativo Tipo de pagamento e Tipo de empresa vs Receita Total (Churn)

sns.barplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Tipo de empresa', 
    y='Receita total', 
    hue='Tipo de pagamento',       
    estimator=sum, 
    palette=['darkred', 'green', 'blue', 'orange'],
)

plt.show()

# %% Contagem de Frequência de Churn em Funcionários e Tipo de empresa

sns.countplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    x='Tipo de empresa',
    hue='Tipo de pagamento',
    palette=['darkred', 'green', 'blue', 'orange']
)

plt.title('Quantidade de Cancelamentos (Frequência)')

# O impacto financeiro é maior no churn das pequenas empresas, mas os índices
# de contagem são bem similares tanto em pequenas quanto micro empresas.

# %% Entendendo a relação entre todas as variáveis analisadas com o impacto do churn

relacao_churn = sns.catplot(
    data=df_churn[df_churn['Churn'] == 'Sim'],
    kind='count',              # Define que o objetivo é contagem
    x='Contrato',              # Eixo X
    hue='Funcionários',        # Barras alinhadas lado a lado
    col='Tipo de empresa',     # Divide em colunas de gráficos
    row='Tipo de pagamento',   # Divide em linhas de gráficos
    palette=['darkred', 'green'],
    height=4,                  # Altura de cada quadrante
    aspect=1.2                 # Proporção de largura
)

relacao_churn.set_axis_labels("Tipo de Contrato", "Quantidade de Churn (Sim)")
relacao_churn.set_titles("{col_name} | {row_name}")
relacao_churn.fig.suptitle('Frequência de Churn por Contrato, Funcionários, Empresa e Pagamento', y=1.05, fontsize=16)

plt.show()

# %% Conclusão

# Churn concentrado em empresas de diferentes tipos (pequena ou micro) com
# contrato mês a mês e forma de pagamento de boleto em pagamento único. 
# Apesar de boleto em pagamento único se destacar, a forma de contrato 
# mês a mês se destaca pela frequência de cancelamentos e também pelo 
# impacto financeiro derivado destes cancelamentos.

# %% Criação do DataFrame com as variáveis categóricas da análise

df_categoricos = df_churn[['Tipo de empresa', 'Possui mais de um sócio',
                            'Funcionários', 'Contrato', 'Churn']]

df_categoricos.head()

# %% Aplicando uma Análise de Correspondência Múltipla (ACM)

acm = prince.MCA(n_components=2).fit(df_categoricos)

# %% Quantidade total de dimensões

acm.J_ # Quantidade total de categorias
acm.K_ # Quantidade de variáveis na análise
quant_dim = acm.J_ - acm.K_ # Quantidade de dimensões

print(f"quantidade total de categorias: {acm.J_}")
print(f"quantidade de variáveis: {acm.K_}")
print(f"quantidade de dimensões: {quant_dim}")

# %% Visualização da matriz binária

binaria = pd.get_dummies(df_categoricos,
                         columns=df_categoricos.columns,
                         dtype=float)

print(binaria)

# %% Obtendo os autovalores

autovalores = acm.eigenvalues_summary
print(autovalores)

# 48.61% da inércia total (variância acumulada)

# %% Obtendo a inércia principal total

print(acm.total_inertia_)

# 1.19 de inércia total (soma de todas as dimensões)

# %% Massas das categorias

print(acm.col_masses_) # Influência de cada categoria sobre as demais

#%% Autovetores das categorias

print(acm.svd_.V.T)

#%% Obtendo as coordenadas do mapa perceptual em coluna

print(acm.column_coordinates(df_categoricos))

# %% Construção do Mapa Perceptual

col_coords = acm.column_coordinates(df_categoricos)

chart_df_col = pd.DataFrame(
    {
        'var_col': col_coords.index,
        'x_col': col_coords[0].values,
        'y_col': col_coords[1].values,
    })

plt.figure(dpi=300)

def label_point(x, y, val, ax):
    a = pd.concat({'x': x, 'y': y, 'val': val}, axis=1)
    for i, point in a.iterrows():
        ax.text(
            point['x'] + 0.03, point['y'] - 0.02, str(point['val']), fontsize=6)

label_point(
    x=chart_df_col['x_col'],
    y=chart_df_col['y_col'],
    val=chart_df_col['var_col'],
    ax=plt.gca())

sns.scatterplot(
    data=chart_df_col,
    x='x_col',
    y='y_col',
    s=40,
    color='red',
    label='Categorias')

sns.despine(top=True, right=True, left=False, bottom=False)
plt.axhline(y=0, color='lightgrey', ls='--')
plt.axvline(x=0, color='lightgrey', ls='--')
plt.tick_params(size=2, labelsize=6)
plt.title('Mapa Perceptual - ACM', fontsize=12)
plt.xlabel(f"Dim. 1: {autovalores.iloc[0, 1]} da inércia", fontsize=8)
plt.ylabel(f"Dim. 2: {autovalores.iloc[1, 1]} da inércia", fontsize=8)
plt.legend(fontsize=8)
plt.show()