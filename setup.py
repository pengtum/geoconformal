from setuptools import setup, find_packages

setup(
    name='geoconformal',
    version='0.4.0',
    description='Geographically Weighted Conformal Prediction Methods (finite-sample-valid GeoCP, Bayesian GeoBCP, and design-based GeoUniCP)',
    author='Peng Luo',
    author_email='pengluo@mit.edu',
    url='https://github.com/pengtum/geoconformal',
    project_urls={
        'Author homepage': 'https://peng-luo.com',
        'Google Scholar': 'https://scholar.google.com/citations?user=Okwd550AAAAJ',
        'Source': 'https://github.com/pengtum/geoconformal',
        'Issues': 'https://github.com/pengtum/geoconformal/issues',
    },
    license='MIT',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'scikit-learn',
        'scipy',
        'geopandas',
        'pandas',
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.7',
)
