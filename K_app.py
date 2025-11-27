import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

# Configuración de la página
st.set_page_config(
    page_title="Análisis K-Means - Estudiantes",
    page_icon="📊",
    layout="wide"
)

# Cargar el modelo y los datos
@st.cache_resource
def load_model_and_data():
    kmeans = joblib.load('kmeans_model.pkl')
    X = joblib.load('X_data.pkl')
    columnas = joblib.load('columnas_numericas.pkl')
    df = pd.read_csv('estudiantes_con_clusters.csv')
    return kmeans, X, columnas, df

# Cargar datos
kmeans, X, columnas_numericas, df = load_model_and_data()

# Calcular métricas
centros_finales = kmeans.cluster_centers_
etiquetas = kmeans.labels_
distancias = cdist(X, centros_finales, 'euclidean')
silhouette_avg = silhouette_score(X, etiquetas)

# Título principal
st.title("📊 Análisis de Clustering K-Means - Estudiantes")
st.markdown("---")

# Sidebar con información general
st.sidebar.header("ℹ️ Información del Modelo")
st.sidebar.metric("Número de Clusters", 2)
st.sidebar.metric("Total de Estudiantes", len(df))
st.sidebar.metric("Coeficiente de Silueta", f"{silhouette_avg:.4f}")
st.sidebar.metric("SSE (Inertia)", f"{kmeans.inertia_:.2f}")
st.sidebar.metric("Iteraciones", kmeans.n_iter_)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Variables Utilizadas")
for col in columnas_numericas:
    st.sidebar.text(f"• {col}")

# Tabs principales
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Resumen General", 
    "🎨 Visualizaciones", 
    "👥 Estudiantes por Cluster",
    "📊 Centroides",
    "🔍 Consultar Estudiante"
])

# TAB 1: Resumen General
with tab1:
    st.header("📈 Resumen General del Clustering")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Contar estudiantes por cluster
    cluster_counts = df['Cluster'].value_counts().sort_index()
    
    with col1:
        st.metric("Cluster 0", cluster_counts[0], f"{(cluster_counts[0]/len(df)*100):.1f}%")
    with col2:
        st.metric("Cluster 1", cluster_counts[1], f"{(cluster_counts[1]/len(df)*100):.1f}%")
    with col3:
        st.metric("Mejor K", "2", "Según Silueta")
    with col4:
        st.metric("Calidad", "Alta" if silhouette_avg > 0.3 else "Media", f"{silhouette_avg:.3f}")
    
    st.markdown("---")
    
    # Gráfico de distribución
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución de Estudiantes por Cluster")
        fig, ax = plt.subplots(figsize=(8, 6))
        cluster_counts.plot(kind='bar', color=['#1f77b4', '#ff7f0e'], ax=ax)
        ax.set_xlabel('Cluster')
        ax.set_ylabel('Número de Estudiantes')
        ax.set_title('Estudiantes por Cluster')
        ax.set_xticklabels([f'Cluster {i}' for i in cluster_counts.index], rotation=0)
        for i, v in enumerate(cluster_counts):
            ax.text(i, v + 1, str(v), ha='center', fontweight='bold')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Características de los Clusters")
        
        # Crear resumen de características
        resumen = []
        for i in range(2):
            cluster_data = df[df['Cluster'] == i][columnas_numericas].mean()
            resumen.append({
                'Cluster': f'Cluster {i}',
                'Estudiantes': cluster_counts[i],
                'Promedio General': cluster_data.mean()
            })
        
        resumen_df = pd.DataFrame(resumen)
        st.dataframe(resumen_df, use_container_width=True)
        
        st.markdown("### 📝 Interpretación")
        st.info("""
        **Cluster 0**: Representa el grupo de estudiantes con características similares.
        
        **Cluster 1**: Representa otro grupo con patrones de comportamiento distintos.
        
        Utiliza las visualizaciones para entender mejor las diferencias entre grupos.
        """)

# TAB 2: Visualizaciones
with tab2:
    st.header("🎨 Visualizaciones Interactivas")
    
    # Selector de variables para visualización
    st.subheader("Visualización 2D")
    col1, col2 = st.columns(2)
    
    with col1:
        x_var = st.selectbox("Selecciona variable para eje X", columnas_numericas, index=0)
    with col2:
        y_var = st.selectbox("Selecciona variable para eje Y", columnas_numericas, index=min(1, len(columnas_numericas)-1))
    
    # Gráfico 2D interactivo
    fig = px.scatter(
        df, 
        x=x_var, 
        y=y_var, 
        color='Cluster',
        title=f'Clustering: {x_var} vs {y_var}',
        labels={'Cluster': 'Cluster'},
        color_continuous_scale='viridis',
        hover_data=columnas_numericas
    )
    
    # Agregar centroides
    centros_df = pd.DataFrame(centros_finales, columns=columnas_numericas)
    fig.add_scatter(
        x=centros_df[x_var],
        y=centros_df[y_var],
        mode='markers',
        marker=dict(size=20, color='red', symbol='x', line=dict(width=2, color='darkred')),
        name='Centroides'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Visualización 3D
    if len(columnas_numericas) >= 3:
        st.subheader("Visualización 3D")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_var_3d = st.selectbox("Variable X (3D)", columnas_numericas, index=0, key='x3d')
        with col2:
            y_var_3d = st.selectbox("Variable Y (3D)", columnas_numericas, index=1, key='y3d')
        with col3:
            z_var_3d = st.selectbox("Variable Z (3D)", columnas_numericas, index=2, key='z3d')
        
        fig_3d = px.scatter_3d(
            df,
            x=x_var_3d,
            y=y_var_3d,
            z=z_var_3d,
            color='Cluster',
            title=f'Clustering 3D: {x_var_3d}, {y_var_3d}, {z_var_3d}',
            labels={'Cluster': 'Cluster'},
            color_continuous_scale='viridis',
            hover_data=columnas_numericas
        )
        
        st.plotly_chart(fig_3d, use_container_width=True)

# TAB 3: Estudiantes por Cluster
with tab3:
    st.header("👥 Detalle de Estudiantes por Cluster")
    
    # Selector de cluster
    cluster_seleccionado = st.selectbox("Selecciona un Cluster", [0, 1])
    
    # Filtrar estudiantes del cluster seleccionado
    estudiantes_cluster = df[df['Cluster'] == cluster_seleccionado]
    
    st.subheader(f"Cluster {cluster_seleccionado} - {len(estudiantes_cluster)} estudiantes")
    
    # Mostrar estadísticas del cluster
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Estadísticas Descriptivas")
        stats = estudiantes_cluster[columnas_numericas].describe()
        st.dataframe(stats, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Distribuciones")
        variable_dist = st.selectbox("Selecciona variable para histograma", columnas_numericas)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(estudiantes_cluster[variable_dist], bins=20, color='skyblue', edgecolor='black')
        ax.set_xlabel(variable_dist)
        ax.set_ylabel('Frecuencia')
        ax.set_title(f'Distribución de {variable_dist} - Cluster {cluster_seleccionado}')
        st.pyplot(fig)
    
    # Tabla de estudiantes
    st.markdown("### 📋 Lista de Estudiantes")
    
    # Agregar distancia al centroide
    estudiantes_cluster_con_dist = estudiantes_cluster.copy()
    indices = estudiantes_cluster.index
    estudiantes_cluster_con_dist['Distancia_Centroide'] = [distancias[i][cluster_seleccionado] for i in indices]
    
    st.dataframe(
        estudiantes_cluster_con_dist.sort_values('Distancia_Centroide'),
        use_container_width=True
    )
    
    # Botón de descarga
    csv = estudiantes_cluster_con_dist.to_csv(index=False)
    st.download_button(
        label=f"📥 Descargar Estudiantes del Cluster {cluster_seleccionado}",
        data=csv,
        file_name=f'cluster_{cluster_seleccionado}_estudiantes.csv',
        mime='text/csv'
    )

# TAB 4: Centroides
with tab4:
    st.header("📊 Análisis de Centroides")
    
    st.subheader("Valores de los Centroides")
    
    # Crear DataFrame de centroides
    centros_df = pd.DataFrame(centros_finales, columns=columnas_numericas)
    centros_df.index = [f'Cluster {i}' for i in range(2)]
    
    st.dataframe(centros_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
    
    st.markdown("---")
    
    # Comparación visual de centroides
    st.subheader("Comparación Visual de Centroides")
    
    variable_comparar = st.selectbox("Selecciona variable para comparar", columnas_numericas, key='comp')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(2)
    valores = [centros_finales[0][columnas_numericas.index(variable_comparar)],
               centros_finales[1][columnas_numericas.index(variable_comparar)]]
    
    bars = ax.bar(x_pos, valores, color=['#1f77b4', '#ff7f0e'])
    ax.set_xlabel('Cluster')
    ax.set_ylabel(variable_comparar)
    ax.set_title(f'Comparación de {variable_comparar} entre Clusters')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'Cluster {i}' for i in range(2)])
    
    for i, (bar, val) in enumerate(zip(bars, valores)):
        ax.text(bar.get_x() + bar.get_width()/2, val, f'{val:.2f}', 
                ha='center', va='bottom', fontweight='bold')
    
    st.pyplot(fig)
    
    # Heatmap de centroides
    st.subheader("Mapa de Calor de Centroides")
    
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(centros_df, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Valor'})
    ax.set_title('Valores de Centroides por Variable')
    st.pyplot(fig)

# TAB 5: Consultar Estudiante
with tab5:
    st.header("🔍 Consultar Estudiante Individual")
    
    st.markdown("""
    Ingresa los datos de un estudiante para predecir a qué cluster pertenecería.
    """)
    
    # Crear formulario para ingresar datos
    with st.form("prediccion_form"):
        st.subheader("Datos del Estudiante")
        
        # Crear inputs dinámicamente basados en las columnas
        inputs = {}
        cols = st.columns(3)
        
        for idx, col_name in enumerate(columnas_numericas):
            with cols[idx % 3]:
                # Obtener rango de valores de la columna
                min_val = float(df[col_name].min())
                max_val = float(df[col_name].max())
                mean_val = float(df[col_name].mean())
                
                inputs[col_name] = st.number_input(
                    col_name,
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    step=(max_val - min_val) / 100
                )
        
        submit_button = st.form_submit_button("🎯 Predecir Cluster")
    
    if submit_button:
        # Crear array con los valores ingresados
        nuevo_estudiante = np.array([inputs[col] for col in columnas_numericas]).reshape(1, -1)
        
        # Predecir cluster
        cluster_predicho = kmeans.predict(nuevo_estudiante)[0]
        distancia_centroide = cdist(nuevo_estudiante, centros_finales, 'euclidean')[0]
        
        # Mostrar resultados
        st.success(f"### ✅ El estudiante pertenece al **Cluster {cluster_predicho}**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Cluster Asignado", f"Cluster {cluster_predicho}")
            st.metric("Distancia al Centroide", f"{distancia_centroide[cluster_predicho]:.4f}")
        
        with col2:
            # Crear gráfico de distancias
            fig, ax = plt.subplots(figsize=(6, 4))
            clusters = [f'Cluster {i}' for i in range(2)]
            bars = ax.bar(clusters, distancia_centroide, color=['green' if i == cluster_predicho else 'gray' for i in range(2)])
            ax.set_ylabel('Distancia Euclidiana')
            ax.set_title('Distancia a cada Centroide')
            
            for bar, dist in zip(bars, distancia_centroide):
                ax.text(bar.get_x() + bar.get_width()/2, dist, f'{dist:.2f}',
                       ha='center', va='bottom')
            
            st.pyplot(fig)
        
        # Mostrar características del cluster asignado
        st.markdown("---")
        st.subheader(f"📊 Características del Cluster {cluster_predicho}")
        
        # Comparar con el promedio del cluster
        cluster_data = df[df['Cluster'] == cluster_predicho][columnas_numericas].mean()
        
        comparacion = pd.DataFrame({
            'Variable': columnas_numericas,
            'Valor Ingresado': [inputs[col] for col in columnas_numericas],
            'Promedio del Cluster': cluster_data.values,
            'Diferencia': [inputs[col] - cluster_data[col] for col in columnas_numericas]
        })
        
        st.dataframe(comparacion.style.background_gradient(subset=['Diferencia'], cmap='RdYlGn_r'), 
                     use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>📊 Análisis K-Means | Desarrollado con Streamlit</p>
</div>
""", unsafe_allow_html=True)