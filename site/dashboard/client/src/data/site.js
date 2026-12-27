// Dados institucionais usados nas páginas legais.
export const site = {
  name: 'Cassyn',
  nameEn: 'Cassyn',
  responsible: 'Gabriel Zambe e João Gava Pinheiro',
  responsibleEn: 'Gabriel Zambe and João Gava Pinheiro',
  // Contato público. Antes de hospedar o site, acrescente um e-mail privado para pedidos sobre dados pessoais.
  contact: 'github.com/ZambePy/Classifica-o-de-Galaxias/issues',
  contactUrl: 'https://github.com/ZambePy/Classifica-o-de-Galaxias/issues',
  lastUpdate: '27/12/2026',
  version: '0.1.0',
};

export const siteName = (lang) => (lang === 'en' ? site.nameEn : site.name);
