import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/SchemaScence',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: "SchemaSense",
      description: "Questions and answers about engineering diagrams, with visible evidence, on your own computer.",
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/SchemaScence' }],
      customCss: [
        '@fontsource-variable/stix-two-text/wght.css',
        '@fontsource-variable/stix-two-text/wght-italic.css',
        '@fontsource-variable/ibm-plex-sans/wght.css',
        '@fontsource/ibm-plex-mono/400.css',
        'katex/dist/katex.min.css',
        './src/styles/report.css',
      ],
      sidebar: [
        {
          label: "Report", translations: { fr: "Rapport" },
          items: [
            { label: "Summary", translations: { fr: "Résumé" }, slug: "index" },
            { label: "1  The pipeline", translations: { fr: "1  La chaîne de traitement" }, slug: "report/pipeline" },
            { label: "2  Evaluation", translations: { fr: "2  Évaluation" }, slug: "report/evaluation" },
            { label: "3  Results", translations: { fr: "3  Résultats" }, slug: "report/results" },
            { label: "4  Discussion", translations: { fr: "4  Discussion" }, slug: "report/discussion" },
          ],
        },
        {
          label: "Using the project", translations: { fr: "Utiliser le projet" },
          items: [
            { label: "Install and run", translations: { fr: "Installer et lancer" }, slug: "guide/install" },
            { label: "Code and files", translations: { fr: "Code et fichiers" }, slug: "guide/code" },
          ],
        },
      ],
    }),
  ],
});
